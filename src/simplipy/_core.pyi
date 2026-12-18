"""Type stub for the compiled Rust inline core (``simplipy._core``).

Hand-written to mirror the ``#[pymethods]`` surface in ``rust/lib.rs``; keep in sync on changes.
Compiled extensions are opaque to static type-checkers, so this stub is what makes the ``Engine``
surface (and the module constants) visible to mypy/pyright downstream and in this package.
``simplipy._core`` is internal: it carries no stability promise.
"""
from typing import Any, Literal

__build__: str
NEAR_MISS_FRAC: float
ARTIFACT_ENV_SWITCHES: list[str]

class CandidateLibrary:
    @property
    def n_candidates(self) -> int: ...
    @property
    def n_filtered(self) -> int: ...

class Engine:
    @staticmethod
    def from_strs(config_yaml: str, rules_json: str, canon: str | None = ...) -> Engine: ...
    def ac_simplify_in_mode(
        self,
        tokens: list[str],
        max_passes: int = ...,
        form: Literal["tagged", "explicit"] = ...,
        explore_budget: int | None = ...,  # None: until a round finds nothing
        *,
        rule_mode: Literal["default", "permissive"],
    ) -> list[str] | None: ...  # None: the answer is past a nesting limit
    #: Simplify in `rule_mode` with artifact rows (and their minted orientation twins)
    #: suppressed at the matcher's fire site -- behaviorally the engine built without
    #: those rows, up to the cross-rule translate state `ac_shadow_census` enumerates.
    def ac_simplify_suppressed(
        self,
        tokens: list[str],
        max_passes: int = ...,
        form: Literal["tagged", "explicit"] = ...,
        explore_budget: int | None = ...,  # None: until a round finds nothing
        suppressed_rows: list[int] = ...,
        *,
        rule_mode: str,
    ) -> list[str] | None: ...  # None: the answer is past a nesting limit
    #: `ac_simplify_in_mode` with the rule steps it took: (answer, [(lhs instance, rhs
    #: instance)]), each fire's rule instance as prefix tokens, in firing order (the steps a whole
    #: answer is held to, each as its rule).
    def ac_simplify_fires(
        self,
        tokens: list[str],
        max_passes: int = ...,
        form: Literal["tagged", "explicit"] = ...,
        explore_budget: int | None = ...,
        *,
        rule_mode: str,
    ) -> tuple[list[str] | None, list[tuple[list[str], list[str]]]]: ...  # None: past a nesting limit
    #: `ac_simplify_fires` with the folds of the call: (answer, [(lhs, rhs)], [(op, [operand],
    #: written)]), each fold the ground rule `op(operands) -> written` as prefix tokens (`op` is
    #: `*`, `+`, `literal` or `ground`), in the order made, discarded constructions included.
    def ac_simplify_trace(
        self,
        tokens: list[str],
        max_passes: int = ...,
        form: Literal["tagged", "explicit"] = ...,
        explore_budget: int | None = ...,
        *,
        rule_mode: str,
    ) -> tuple[list[str] | None, list[tuple[list[str], list[str]]],
               list[tuple[str, list[list[str]], list[str]]]]: ...
    def ac_simplify_infix_in_mode(
        self,
        tokens: list[str],
        max_passes: int = ...,
        explore_budget: int | None = ...,  # None: until a round finds nothing
        *,
        rule_mode: Literal["default", "permissive"],
    ) -> str | None: ...  # None: the answer, as read, is past a nesting limit
    def prettify(
        self,
        tokens: list[str],
        digits: int = ...,
        form: Literal["infix", "explicit", "tagged"] = ...,
        precision: int | None = ...,  # significant digits of a float; None: its shortest decimal
        *,
        check_structure: bool = ...,  # answer (display, whether it keeps the structure)
        keep_grouping: bool = ...,  # every sum grouped as the explicit tokens group it
        rule_mode: str,  # the mode whose constructors read the expression ('default': strict)
    ) -> str | list[str] | tuple[str | list[str], bool] | None: ...  # None: the display is past a nesting limit
    def number_form(
        self,
        tokens: list[str],
        digits: int = ...,
        place: Literal["coefficient", "alone", "exponent"] = ...,
        *,
        rule_mode: str,  # the mode whose constructors read the number ('default': strict)
    ) -> Literal["exact", "pi", "sum", "float"] | None: ...  # None: the tokens read as no number
    def ac_simplify_explore(
        self,
        tokens: list[str],
        max_passes: int = ...,
        form: Literal["tagged", "explicit"] = ...,
        explore_budget: int = ...,
        *,
        rule_mode: Literal["default", "permissive"],
    ) -> list[str] | None: ...  # None: the answer is past a nesting limit
    def ac_ordered_below_in(self, a: list[str], b: list[str], *, rule_mode: str) -> bool: ...
    #: Census of the nodes `mu` charges, over the bare canonical forms of a batch.
    def ac_node_census(self, exprs: list[list[str]]) -> dict[str, int]: ...
    def ac_canonical_keys(
        self, exprs: list[list[str]], *, rule_mode: str, canon: str | None = ...
    ) -> list[list[str] | None]: ...
    #: Masking's collection of degrees of freedom for named constants: each ground part holding
    #: a named constant used more than once and a fitted constant used nowhere else becomes one
    #: ``<constant>``; the tokens come back in ``form``, or as given where nothing is collected.
    def collect_parameters(self, tokens: list[str], form: str = ...) -> list[str]: ...
    def mine_sources(self, enumerated: list[list[str]], *, rule_mode: str) -> list[list[str]]: ...
    #: The class of a candidate target (its ground parts as the engine reads them, and the
    #: canonical key): (the candidate as the library writes it, the key), or None.
    def mine_candidate_class(
        self, candidate: list[str], *, rule_mode: str
    ) -> tuple[list[str], list[str]] | None: ...
    def mine_mark(self, source: list[str], *, rule_mode: str) -> list[str]: ...
    def ac_translate_preview(
        self, rules: list[tuple[list[str], list[str]]], *, rule_mode: str
    ) -> list[tuple[list[str], list[str], int]]: ...
    def law_instance(self, lhs: list[str], rhs: list[str], *, rule_mode: str) -> str | None: ...
    def ac_complexity(self, tokens: list[str], canon: Literal["default", "mode"] = ..., *, rule_mode: Literal["default", "permissive"]) -> int: ...
    def ac_complexity_certified(self, tokens: list[str], canon: Literal["default", "mode"] = ..., *, rule_mode: Literal["default", "permissive"]) -> int: ...
    def ac_rules_info_in_mode(self, *, rule_mode: str) -> tuple[int, int, int, int]: ...
    def mode_rules_len(self, *, rule_mode: str) -> int | None: ...
    def mode_rules_canon(self, *, rule_mode: str) -> str: ...
    #: (lhs, rhs, source_index) per SERVED rule -- the matcher's own set, including the
    #: orientation twins minted at load, which no artifact row corresponds to.
    def ac_served_rules_in_mode(
        self, *, rule_mode: str
    ) -> list[tuple[list[str], list[str], int]]: ...
    def ac_registry_dropped(self) -> int: ...
    def ac_rules_drop_census(self, *, rule_mode: str) -> dict[str, int]: ...
    #: The shadow census: every translate-time skip caused by cross-rule state, as
    #: (victim_row, owner_row, owner_was_twin, kind) -- kind is "twin-shadow".
    #: Removing an owner row resurrects its victims' entries; see
    #: `ac_simplify_suppressed`.
    def ac_shadow_census(self, *, rule_mode: str) -> list[tuple[int, int, bool, str]]: ...
    def interval_domain_extension_p(
        self,
        source: list[str],
        src_params: list[float],
        target: list[str],
        tgt_params: list[float],
    ) -> float | None: ...
    def find_rule(
        self,
        source: list[str],
        simplified_length: int,
        max_target: int | None,
        candidates: list[list[str]],
        var_names: list[str],
        x_flat: list[float],
        n_rows: int,
        challenges: int = ...,
        retries: int = ...,
        seed: int = ...,
        rtol: float = ...,
        atol: float = ...,
        min_informative: int | None = ...,
        *,
        rule_mode: str,
    ) -> list[str] | None: ...
    def registry_mint_refusal(
        self, source: list[str], mark: list[str], target: list[str], var_names: list[str]
    ) -> str | None: ...
    #: The load's verdict on one rule read in `rule_mode`: the refusing gate's name
    #: (`const-count-increase`, `not-ordered-below`, `engine-owned-law`, ...) or None.
    def load_refusal(self, lhs: list[str], rhs: list[str], *, rule_mode: str,
                     canon: str | None = None) -> str | None: ...
    def slow_operator(self, lhs: list[str], rhs: list[str]) -> str | None: ...
    #: the first side of `rules` past a nesting limit, as the refusal naming `set`, the rule and
    #: the side; None when every side is within both limits
    def rule_set_refusal(self, set: str, rules: list[tuple[list[str], list[str]]]) -> str | None: ...
    def nesting_depths(self, tokens: list[str]) -> tuple[int, int]: ...
    # the length gate on infix text: read within both nesting limits and the token cap?
    def infix_within_the_limits(self, text: str) -> bool: ...
    def is_valid(self, tokens: list[str]) -> bool: ...
    def prefix_to_infix(
        self, tokens: list[str], power: Literal["func", "**"] = ..., realization: bool = ...
    ) -> str: ...
    def prefix_to_assignments(
        self, tokens: list[str], power: Literal["func", "**"] = ..., realization: bool = ...,
        temporary: str = ..., height: int = ...
    ) -> tuple[list[tuple[str, str]], str]: ...
    def to_tagged_syntactic(self, tokens: list[str]) -> list[str]: ...
    def to_prefix_syntactic(self, tokens: list[str]) -> list[str]: ...
    def check_form(self, tokens: list[str]) -> None: ...
    #: the tokens with every defined function expanded into its definition (either dialect)
    def expand_defined(self, tokens: list[str]) -> list[str]: ...
    #: the written price of explicit prefix tokens, in milli-bits (no mode, nothing read)
    def written_complexity(self, tokens: list[str]) -> int: ...
    def infix_to_prefix(self, infix_expression: str) -> list[str]: ...
    def convert_expression(self, prefix_expr: list[str]) -> list[str]: ...
    def parse(
        self, infix_expression: str, convert_expression: bool = ..., mask_numbers: bool = ...,
        strict: bool = ...
    ) -> list[str]: ...
    def operators_to_realizations(self, tokens: list[str]) -> list[str]: ...
    def realizations_to_operators(self, tokens: list[str]) -> list[str]: ...
    def evaluate_constant_subtree(self, tokens: list[str]) -> str | None: ...
    @staticmethod
    def py_float_repr(x: float) -> str: ...
    def evaluate_batch(
        self,
        tokens: list[str],
        var_names: list[str],
        x_flat: list[float],
        n_rows: int,
        params: list[float],
    ) -> list[float]: ...
    @staticmethod
    def allclose(
        a: list[float], b: list[float], rtol: float = ..., atol: float = ...
    ) -> bool: ...
    def interval_finite_ae(self, tokens: list[str]) -> bool: ...
    def interval_class(self, tokens: list[str]) -> str: ...
    def interval_value_components(
        self, tokens: list[str]
    ) -> tuple[bool, bool, bool, bool] | None: ...
    def interval_horizon_misses(self) -> int: ...
    def interval_node_budget_misses(self) -> int: ...
    def interval_unanalyzable_misses(self) -> int: ...
    #: Sources the mint could not judge and refused (fail closed), process-wide.
    def mint_undecided_misses(self) -> int: ...
    #: Rewrite steps the step cap refused, process-wide (a resource limit; 0 on the gated corpora).
    def step_cap_binds(self) -> int: ...
    #: The caps that bound in the last simplify call on this thread (bits: 1 steps, 2 max_passes,
    #: 4 effort, 8 allowance), read and reset.
    def ac_call_status(self) -> int: ...
    #: The work of the last default (effort=None) simplify call on this thread, in the meter's
    #: units: a function of that call's input alone (0 before the first).
    def ac_call_work(self) -> int: ...
    def interval_value_set_box(
        self, tokens: list[str], los: list[float], his: list[float], real: bool = False
    ) -> tuple[bool, bool, bool, bool, float, float] | None: ...
    def interval_domain_extension(
        self, source: list[str], target: list[str]
    ) -> float | None: ...
    def mining_progress(self) -> tuple[int, int]: ...
    def build_candidate_library(
        self,
        candidates: list[list[str]],
        var_names: list[str],
        x_flat: list[float],
        n_rows: int,
        *,
        rule_mode: str,
    ) -> CandidateLibrary: ...
    def find_rule_lib(
        self,
        source: list[str],
        library: CandidateLibrary,
        max_target: int | None = ...,
        challenges: int = ...,
        retries: int = ...,
        seed: int = ...,
        rtol: float = ...,
        atol: float = ...,
        min_informative: int | None = ...,
        *,
        rule_mode: str,
        confirm_x: list[float] | None = ...,
        confirm_rows: int = ...,
        confirm_min_informative: int | None = ...,
        confirm_seed: int = ...,
        exclusions: list[list[str]] = ...,
        # the interval node budget of the scan (the mine's; None: the process's)
        node_budget: int | None = ...,
    ) -> list[str] | None: ...
    def find_rule_lib_traced(
        self,
        source: list[str],
        library: CandidateLibrary,
        max_target: int | None = ...,
        challenges: int = ...,
        retries: int = ...,
        seed: int = ...,
        rtol: float = ...,
        atol: float = ...,
        min_informative: int | None = ...,
        *,
        rule_mode: str,
        confirm_x: list[float] | None = ...,
        confirm_rows: int = ...,
        confirm_min_informative: int | None = ...,
        confirm_seed: int = ...,
        exclusions: list[list[str]] = ...,
        # the interval node budget of the scan (the mine's; None: the process's)
        node_budget: int | None = ...,
    ) -> tuple[list[str] | None, list[tuple[list[str], list[str], str]]]: ...
    def judge_hint(
        self,
        source: list[str],
        hint: list[str],
        library: CandidateLibrary,
        challenges: int = ...,
        retries: int = ...,
        seed: int = ...,
        rtol: float = ...,
        atol: float = ...,
        min_informative: int | None = ...,
        *,
        rule_mode: str,
        confirm_x: list[float] | None = ...,
        confirm_rows: int = ...,
        confirm_min_informative: int | None = ...,
        confirm_seed: int = ...,
        exclusions: list[list[str]] = ...,
        # the interval node budget of the scan (the mine's; None: the process's)
        node_budget: int | None = ...,
    ) -> tuple[bool, str]: ...
    #: The overlap gate's undecided reading (fail closed): does the mint refuse ``source`` as a
    #: variable-free source the interval layer cannot read (``worker::variable_free_reading``)?
    def mint_undecided(
        self,
        source: list[str],
        var_names: list[str],
        *,
        node_budget: int | None = ...,
    ) -> bool: ...
    def prefilter_agrees(
        self,
        source: list[str],
        target: list[str],
        var_names: list[str],
        x_flat: list[float],
        n_rows: int,
        *,
        rtol: float,
        atol: float,
    ) -> bool | None: ...
    def judge_pair(
        self,
        source: list[str],
        target: list[str],
        var_names: list[str],
        x_flat: list[float],
        n_rows: int,
        challenges: int = ...,
        retries: int = ...,
        seed: int = ...,
        rtol: float = ...,
        atol: float = ...,
        min_informative: int | None = ...,
        *,
        rule_mode: str,
    ) -> tuple[bool, str]: ...
    def set_mode_rules(
        self, rule_mode: str, rules: list[tuple[list[str], list[str]]] | None, *,
        canon: str | None = ...
    ) -> None: ...
    def rules_in_sync(self, rules: list[tuple[list[str], list[str]]]) -> bool: ...
    def mine_one_length(
        self,
        sources: list[list[str]],
        library: CandidateLibrary,
        max_target: int | None = ...,
        challenges: int = ...,
        retries: int = ...,
        seed: int = ...,
        rtol: float = ...,
        atol: float = ...,
        min_informative: int | None = ...,
        relaxed_kruskal: bool = ...,
        *,
        rule_mode: str,
        index_offset: int = ...,
        # the global source index of each entry (default: index_offset + position)
        indices: list[int] | None = ...,
        # global source index -> targets the judge loop refused for that source
        exclusions: dict[int, list[list[str]]] | None = ...,
        confirm_x: list[float] | None = ...,
        confirm_rows: int = ...,
        confirm_min_informative: int | None = ...,
        confirm_seed: int = ...,
        # the interval node budget of the scan (the mine's; None: the process's)
        node_budget: int | None = ...,
    ) -> list[tuple[int, list[str], list[str]]]: ...
    def exist_constants_fit_linear(
        self,
        candidate: list[str],
        var_names: list[str],
        x_flat: list[float],
        n_rows: int,
        y_target: list[float],
        rtol: float = ...,
        atol: float = ...,
    ) -> bool | None: ...
    def exist_constants_fit(
        self,
        candidate: list[str],
        var_names: list[str],
        x_flat: list[float],
        n_rows: int,
        y_target: list[float],
        rtol: float = ...,
        atol: float = ...,
        n_restarts: int = ...,
        seed: int = ...,
    ) -> bool: ...

def core_serialization_ops() -> dict[str, dict[str, Any]]: ...
#: Set the process's interval node budget (None: the default); returns the previous one.
#: The judge reads the default whatever it is; a mine's scan names its own.
def set_interval_node_budget(budget: int | None) -> int: ...
#: This process's miss counters: (horizon, node budget, unanalyzable, mint).
def miss_counters() -> tuple[int, int, int, int]: ...
#: The threads of the core's pool (rayon's, capped by `RAYON_NUM_THREADS`).
def mine_threads() -> int: ...
#: The numeral grammar (`rust/utils.rs`), the one definition `simplipy.utils` calls.
def is_numeric_string(token: str) -> bool: ...
#: Reserved numeric spellings (`inf`, `1_000`, `0x10`, `1/0`, `--5`): values to a standard
#: numeric reader or malformed numerals, refused at every boundary; the one definition
#: `simplipy.utils` calls.
def reserved_numeric_spelling(token: str) -> bool: ...
#: The f64 realisation bar of a rule spelled with a 0.15 head (`rust/battery.rs`): None when the
#: ordinary realisation axis decides, else the deployed bar's (agree, probes, first differing
#: probe). The contract judge ANDs it into `realised`; the f64 mine applies the same function.
def f64_bar(lhs: list[str], rhs: list[str], var_names: list[str],
            arity: dict[str, int]) -> tuple[bool, int, list[float] | None] | None: ...
#: The f64 bar as the contract judge reads it: each variable probed over its slot sort's values
#: (`sorts[i]` one of `?!$_`), and the probes that differ where an operation overflowed or
#: underflowed returned for the judge: (agree, probes, first differing probe, range probes, kind
#: probes). With `kinds`, a probe's two sides are read in kind (strict's second reading: true in the
#: reals, float64's kinds kept), else by float64's agreement (within 8 units in the last place, the
#: two zeros one value); the kind probes are those where the reals' reading at float resolution read
#: nothing, for the judge.
def f64_bar_sorted(lhs: list[str], rhs: list[str], var_names: list[str], sorts: str,
                   arity: dict[str, int], *, kinds: bool = False
                   ) -> tuple[bool, int, list[float] | None, list[list[float]],
                              list[list[float]]] | None: ...
#: An answer's own range event, which excuses nothing in strict (strict's reading alone,
#: `rust/battery.rs` `answer_range_bar`): the first of the f64 bar's probes (and with `ladder` the
#: magnitude ladder's) where only the answer left float64's range, to +-inf, 0 or NaN, and its
#: double is not its true value (the used variables' values), or None.
def answer_range_bar(lhs: list[str], rhs: list[str], var_names: list[str], sorts: str,
                     arity: dict[str, int], *, ladder: bool = ...) -> list[float] | None: ...
#: Permissive's inclusion of float64, which leaves out a rule whose float64 truth rests on a
#: division by an exact zero (`rust/battery.rs` `division_bar`): the first of the f64 bar's probes
#: (and with `ladder` the magnitude ladder's) where float64's sides agree, a side divides by an
#: exact zero, and read with that division as no value the left side has a value the right side
#: does not agree with (the used variables' values), or None.
def division_bar(lhs: list[str], rhs: list[str], var_names: list[str], sorts: str,
                 arity: dict[str, int], *, ladder: bool = ...) -> list[float] | None: ...
#: The same reading at one point: does float64 read with a division by an exact zero as no value
#: refuse the two sides (compiled over one name list) at `env`? None where a side has no f64 kernel.
def table_division_refuses(lhs: TableExpr, rhs: TableExpr, env: list[float]) -> bool | None: ...
#: The zero-sign bar (`rust/battery.rs`): strict's reading of a zero's sign at the deployed bar's
#: probes, each variable over its slot sort's values: (holds, probes, first refusing probe, its
#: event, first probe where a value that turns on a zero's sign refuses it), or None for a fully
#: numeric pair and for a right side with a `<constant>`.
def zero_sign_bar_sorted(lhs: list[str], rhs: list[str], var_names: list[str], sorts: str,
                         arity: dict[str, int]
                         ) -> tuple[bool, int, list[float] | None, str | None,
                                    list[float] | None] | None: ...
#: Strict's reading of a zero's sign at one point: the event of the two sides (compiled over one
#: name list) at `env` that is not isolated along the names at the indices `along`, or None. With
#: `answer`, a whole answer's reading in its context: a value that turns on a zero's sign wherever
#: the two sides differ, an infinity included.
def table_zero_sign_refusal(lhs: TableExpr, rhs: TableExpr, env: list[float],
                            along: list[int], answer: bool = False) -> str | None: ...
#: Strict's reading of a pole's sign at one point: None where the two sides (compiled over one
#: name list) do not differ at `env` by the sign of an infinity at a pole alone, else whether that
#: point is isolated along the names at the indices `along`, where the two sides agree.
def table_pole_sign(lhs: TableExpr, rhs: TableExpr, env: list[float],
                    along: list[int]) -> bool | None: ...
#: Is `env` an isolated two-signed pole of the side `lhs`: an operation reads an exact zero as a
#: pole there, alone along a name at the indices `along`, and takes opposite signs beside it? There
#: strict promises no value of float64's.
def table_two_signed_pole(lhs: TableExpr, env: list[float], along: list[int]) -> bool: ...
#: The ground-composite policy on a rule's right side (a variable-free composite).
def policy_ground_composite(rhs: list[str]) -> bool: ...
#: The no-duplication policy: does the right side use a `_` slot more often than the left?
def policy_duplicates(lhs: list[str], rhs: list[str]) -> bool: ...
#: The judge's measure (clause (b)): the volume of the largest certified cell where `source` is
#: undefined and `target` has a value, read in the table's real values, or with `f64` in
#: float64's (saturations included); None when undecided.
def table_extension_width(source: list[str], src_params: list[float], target: list[str],
                          tgt_params: list[float], arity: dict[str, int],
                          f64: bool = ...) -> float | None: ...
#: The alignment of a constant collapse: where `rhs` is `lhs` with variable-free subtrees that
#: hold a `<constant>` each replaced by a `<constant>`, per right-side constant the left
#: subtree's (start, end) and the index of its first constant; None where it is no collapse.
def collapse_spans(lhs: list[str], rhs: list[str], var_names: list[str],
                   arity: dict[str, int]) -> list[tuple[int, int, int]] | None: ...
#: The engine's nonconstant-entire certificate: are the level sets of `tokens` null, in
#: float64's reading (`f64`) or the reals'?
def nonconstant_entire(tokens: list[str], arity: dict[str, int], f64: bool = ...) -> bool: ...
#: Permissive's own simplifications, as the core names them.
def permissive_simplifications() -> list[str]: ...
#: The schemas of permissive's named steps: [(name, [(lhs, rhs)])], every entry in
#: `permissive_simplifications`'s order, an entry that is a reading with none.
def permissive_schemas() -> list[tuple[str, list[tuple[list[str], list[str]]]]]: ...
def laws() -> list[tuple[str, str]]: ...
#: The evidence policy: is `tokens` finite on a positive-measure set of its variables and
#: constants, in float64's values (`f64`) or the table's real ones? None when undecided.
def table_evidence(tokens: list[str], arity: dict[str, int], f64: bool) -> bool | None: ...
#: Evidence in a rule mode (`'default'` or `'permissive'`): float64's for f64; float64's or the
#: reals' for permissive, which includes f64. None when undecided.
def table_mode_evidence(tokens: list[str], arity: dict[str, int], mode: str) -> bool | None: ...
#: Permissive's reading at float resolution of `lhs` against `rhs` at one point (each of `names`
#: bound to its table spec in `values`): ('agree' | 'differ', nan, nan) from a rigorous enclosure,
#: ('doubles', a, b) read at the precision the point demands, or None (nothing read); with
#: `enclosure_only`, the enclosure's verdict alone.
def table_float_resolution(lhs: list[str], rhs: list[str], names: list[str],
                           values: list[tuple[str, str, str]],
                           arity: dict[str, int], *,
                           enclosure_only: bool = ...) -> tuple[str, float, float] | None: ...
#: The interval enclosure over the whole domain (every variable and constant over the finite
#: reals) in float64's values (`f64`) or the reals': (has_fin, pinf, ninf, nan, lo, hi).
def table_value_set(tokens: list[str], arity: dict[str, int],
                    f64: bool) -> tuple[bool, bool, bool, bool, float, float] | None: ...
#: Eligibility (a constant owes a value only where its expression is finite): does `tokens`, its
#: constants bound to `params`, owe a witness there, being finite on a positive-measure set of its
#: variables? The one evidence function decides it
#: at the tuple; where it cannot, a witness is owed.
def table_owes_at(tokens: list[str], params: list[float], arity: dict[str, int],
                  f64: bool = ...) -> bool: ...
#: THE TABLE (`rust/table.rs`): an expression compiled against each mode's values.
class TableExpr:
    def __init__(self, tokens: list[str], names: list[str], arity: dict[str, int]) -> None: ...
    @property
    def names(self) -> list[str]: ...
    def eval_real(
        self, env: list[tuple[str, str, str]], dps: int
    ) -> tuple[tuple[str, str, str], bool, bool, bool, tuple[str, str, str],
               tuple[str, str, str], tuple[str, str, str]]: ...
    def eval_float_resolution(
        self, env: list[tuple[str, str, str]], dps: int
    ) -> tuple[str, str, str] | None: ...
    def eval_f64(self, env: list[float]) -> tuple[float, bool]: ...
    #: `eval_f64` at many points (`cols[i]` the i-th name's value per row): values, in-range flags.
    def eval_f64_rows(self, cols: list[list[float]]) -> tuple[list[float], list[bool]]: ...
#: The table's real reading of a literal token: (kind, a, b), or None.
def table_literal_real(token: str) -> tuple[str, str, str] | None: ...
#: The table's f64 reading of a literal token: the nearest double, or None.
def table_literal_f64(token: str) -> float | None: ...
#: The table's quantifier of a slot sort: [(spec, tag)], the tag `real`, `atom` or `isolated`.
def table_sort_atoms(sort: str, permissive: bool) -> list[tuple[tuple[str, str, str], str]]: ...
#: The table's class comparison of two values' kinds, or None when both are finite.
def table_compare_classes(left: str, right: str) -> str | None: ...
#: The table's f64 agreement of two doubles (within 8 units in the last place).
def table_f64_agree(a: float, b: float) -> str: ...
#: The table's f64 agreement of a fully numeric rewrite: the same double, a zero's sign included.
def table_f64_same(a: float, b: float) -> bool: ...
#: The ground evaluator's verdict on a fully numeric rule: strict's (a) the same double, strict's
#: (b) the same real value with float64's kinds kept, the reals' comparison (None: unread), and
#: permissive's reading of the table at float resolution. None where a side cannot be read.
def ground_rule_verdict(
    lhs: list[str], rhs: list[str], arity: dict[str, int]
) -> tuple[bool, bool, bool | None, bool] | None: ...
#: The structural f64 comparison (has the deployed algebra diverged?).
def table_f64_structural(a: float, b: float) -> str: ...
#: The units in the last place between two doubles; None across a sign change.
def table_ulp_gap(a: float, b: float) -> int | None: ...
TABLE_REALISED_ULP: int
TABLE_BASE_DPS: int
TABLE_MAX_DPS: int
#: The f64 magnitude ladder (`table::F64_MAGNITUDES`): the judge's f64 lane and the f64 mint read it.
TABLE_F64_MAGNITUDES: list[float]
#: The f64 range event (`rust/numeric.rs`): did the operation `op` on `args` overflow or
#: underflow to `value`? None for an operator outside the table. The one definition the
#: miner's scan and `simplipy.verify` share.
def range_event(op: str, args: list[float], value: float) -> bool | None: ...
#: Every operator's float64 kernel (`rust/numeric/kernels.rs`), element-wise over aligned,
#: C-contiguous float64 buffers with the GIL released: `out[i] = name(x[i])`. An operand of one
#: element is broadcast; `out` must be writable and overlap no operand. ValueError for an
#: unknown kernel or mismatched lengths.
def kernel_unary(name: str, x: Any, out: Any) -> None: ...
def kernel_binary(name: str, a: Any, b: Any, out: Any) -> None: ...
#: The scalar paths of the two maps: the same kernels on one float (ValueError for an unknown name).
def kernel_unary_scalar(name: str, x: float) -> float: ...
def kernel_binary_scalar(name: str, a: float, b: float) -> float: ...
#: The base-10 logarithm from the core's elementary-function source (the judge's precision budgets).
def elementary_log10(x: float) -> float: ...
