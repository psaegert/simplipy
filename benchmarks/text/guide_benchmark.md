The published benchmark is pre-registered, and `benchmarks/ecdf_vs_sympy.py` runs it end to end.
Each arm is paired per row against SymPy 1.14.0's `simplify()` under a 1 s cap, on three declared
corpora: a symbolic-regression training prior of flash-ansr (seed 20260830,
n = {{meta.rows.unmasked:,}}), the same prior under the engine mask policy 'all'
(n = {{meta.rows.masked:,}}), and an external neutral problem set (SOOSE fc/nc/wc,
n = {{meta.rows.external:,}}; every row compiles in the engine language). The published run
measured simplipy {{meta.simplipy}} with that release's default engine, `{{meta.engine}}` at its
pinned revision, loaded with `SimpliPyEngine.load(install=True)`: `strict` is `simplify(expr)`, the shipped default, and
`permissive` is `simplify(expr, mode='permissive')`, both at the default call. The machine is an
otherwise idle AMD Ryzen 9 9950X (BLAS and Rayon thread caps at 1). For each corpus SymPy's rows
run first, on {{meta.sympy_workers}} worker processes, each pinned to a core of its own, the
core's second hardware thread idle, and each row is timed in its worker from building the SymPy
expression through `simplify()`, the 1 s cap covering the same span (SymPy already simplifies
while it builds, and SimpliPy's clock includes reading its input); SimpliPy's arms then run one after another on one pinned core, timed as the median of 3
calls per row after a 20-row warm-up. Scoring: ratio = `complexity(output)` /
`complexity(input)`, every arm's answers, SymPy's included, priced in one measure, `strict`'s
(the default of `complexity`), so every arm's ratio on a row has the same denominator; lower is
better, means carry bootstrap 95% CIs, and "made bigger" is the share of rows where an arm's
answer prices above its input. The pre-registered scoring priced each SimpliPy arm in its own
mode's measure instead; it was changed after the run, because each mode reads an input at its own
price, so the two modes' ratios did not share a denominator and could not be compared. In its own
measure, the one its `simplify` descends, `permissive`'s mean ratio is
{{stats.unmasked.permissive.own.ratio_mean:.3f}} / {{stats.masked.permissive.own.ratio_mean:.3f}} /
{{stats.external.permissive.own.ratio_mean:.3f}} across the corpora (`strict`'s own measure is the
one used here). SymPy
is censored (a 1 s timeout, or an answer with no spelling in the engine's language) on
{{stats.unmasked.sympy.censored_ratio:,}} / {{stats.masked.sympy.censored_ratio:,}} /
{{stats.external.sympy.censored_ratio:,}} rows of the three corpora
({{stats.unmasked.sympy.censored_ratio_share:.1%}} / {{stats.masked.sympy.censored_ratio_share:.1%}} /
{{stats.external.sympy.censored_ratio_share:.1%}}); censored rows score ratio 1.0 in every mean and
table stat, the charitable choice, and end the ratio ECDFs below 1.
{{stats.unmasked.sympy.censored_t:,}} / {{stats.masked.sympy.censored_t:,}} /
{{stats.external.sympy.censored_t:,}} rows ({{stats.unmasked.sympy.censored_t_share:.1%}} /
{{stats.masked.sympy.censored_t_share:.1%}} / {{stats.external.sympy.censored_t_share:.1%}}) hit
the cap and end the wall-clock ECDFs below 1.

| corpus (info only) | arm (info only) | mean ratio [95% CI] ↓ | strictly simplified ↑ | made bigger ↓ | median time ↓ |
|---|---|---|---|---|---|
| SR prior, unmasked | SimpliPy strict (default) | {{stats.unmasked.strict.ratio_mean:.3f}} [{{stats.boot_ci_mean_ratio.unmasked/strict.0:.3f}}, {{stats.boot_ci_mean_ratio.unmasked/strict.1:.3f}}] | {{stats.unmasked.strict.wins:.1%}} | {{stats.unmasked.strict.bigger:pct}} | {{stats.unmasked.strict.t_p50_us:,.0f}} µs |
| SR prior, unmasked | SimpliPy permissive | {{stats.unmasked.permissive.ratio_mean:.3f}} [{{stats.boot_ci_mean_ratio.unmasked/permissive.0:.3f}}, {{stats.boot_ci_mean_ratio.unmasked/permissive.1:.3f}}] | {{stats.unmasked.permissive.wins:.1%}} | {{stats.unmasked.permissive.bigger:pct}} | {{stats.unmasked.permissive.t_p50_us:,.0f}} µs |
| SR prior, unmasked | SymPy simplify | {{stats.unmasked.sympy.ratio_mean:.3f}} [{{stats.boot_ci_mean_ratio.unmasked/sympy.0:.3f}}, {{stats.boot_ci_mean_ratio.unmasked/sympy.1:.3f}}] | {{stats.unmasked.sympy.wins:.1%}} | {{stats.unmasked.sympy.bigger:pct}} | {{stats.unmasked.sympy.t_p50_ms:,.1f}} ms |
| SR prior, masked | SimpliPy strict (default) | {{stats.masked.strict.ratio_mean:.3f}} | {{stats.masked.strict.wins:.1%}} | {{stats.masked.strict.bigger:pct}} | {{stats.masked.strict.t_p50_us:,.0f}} µs |
| SR prior, masked | SimpliPy permissive | {{stats.masked.permissive.ratio_mean:.3f}} | {{stats.masked.permissive.wins:.1%}} | {{stats.masked.permissive.bigger:pct}} | {{stats.masked.permissive.t_p50_us:,.0f}} µs |
| SR prior, masked | SymPy simplify | {{stats.masked.sympy.ratio_mean:.3f}} | {{stats.masked.sympy.wins:.1%}} | {{stats.masked.sympy.bigger:pct}} | {{stats.masked.sympy.t_p50_ms:,.1f}} ms |
| external set | SimpliPy strict (default) | {{stats.external.strict.ratio_mean:.3f}} | {{stats.external.strict.wins:.1%}} | {{stats.external.strict.bigger:pct}} | {{stats.external.strict.t_p50_us:,.0f}} µs |
| external set | SimpliPy permissive | {{stats.external.permissive.ratio_mean:.3f}} | {{stats.external.permissive.wins:.1%}} | {{stats.external.permissive.bigger:pct}} | {{stats.external.permissive.t_p50_us:,.0f}} µs |
| external set | SymPy simplify | {{stats.external.sympy.ratio_mean:.3f}} | {{stats.external.sympy.wins:.1%}} | {{stats.external.sympy.bigger:pct}} | {{stats.external.sympy.t_p50_ms:,.1f}} ms |

Rows made bigger: {{stats.totals.strict.n_bigger_sr:,}} of the {{stats.totals.strict.n_sr:,}} SR
rows in `strict`, {{stats.totals.permissive.n_bigger_sr:,}} in `permissive`, and
{{stats.totals.sympy.n_bigger_sr:,}} for SymPy's `simplify`; on the external set
{{stats.external.strict.n_bigger:,}}, {{stats.external.permissive.n_bigger:,}} and
{{stats.external.sympy.n_bigger:,}} of {{meta.rows.external:,}}. A `permissive` answer prices above
its input in `strict`'s measure where `permissive` reads the input differently from `strict`: an
input that divides by an exact zero (`pow(x8 - x8, -2)`), which `strict` reads by its limit and
`permissive` as `nan`, or an exact constant `permissive` keeps where `strict` folds the number
(`8*log(4) + 81.40001106055401` against `92.49036594951315`). In each mode's own measure,
{{stats.totals.strict.n_bigger_sr_own:,}} and {{stats.totals.permissive.n_bigger_sr_own:,}} of the
SR rows are made bigger, and {{stats.external.strict.own.n_bigger:,}} and
{{stats.external.permissive.own.n_bigger:,}} of the external ones. SymPy's medians cover the
rows it finished. Paired wall clock on the same rows: median speedup
{{stats.unmasked.strict.paired_speedup.median:,.0f}}× / {{stats.masked.strict.paired_speedup.median:,.0f}}× /
{{stats.external.strict.paired_speedup.median:,.0f}}× across the corpora (`strict` against SymPy,
over the rows SymPy finished), and the slowest `strict` row took
{{stats.unmasked.strict.t_max_ms:,.1f}} / {{stats.masked.strict.t_max_ms:,.1f}} /
{{stats.external.strict.t_max_ms:,.1f}} ms.

**SymPy's answers in SimpliPy's reading.** On {{@judge_scope}}, each rewrite SymPy made (its
censored rows aside) is judged by SimpliPy's rule judge as a whole answer, as SimpliPy's own
answers are held to their modes, here without SimpliPy's steps or its record of the numbers it
computed, which only SimpliPy's answers have: in `strict`, float64's values of the two sides
agree within rounding at every point the judge reads, or the identity holds over the reals and
float64 gives both sides the same kind of value (both finite, the same infinity, or both
undefined; a zero's sign counts where an operation reads it); in `permissive`, the reals' values
agree at float resolution, or `strict` allows the rewrite, or one of permissive's named steps
makes it (they may drop a domain or a sign: `sqrt(x^2)` becomes `x`). This is SimpliPy's reading
in float64 over the reals, not SymPy's own semantics: SymPy reads its symbols as real numbers
too, but makes its own choices where an expression has no value. SymPy's rewrite is judged from
the input as SymPy received it: the benchmark hands SymPy each root `rootn(x, n)` as the power
`x**(1/n)`, which SymPy reads as the principal root (not real for `x < 0` and odd `n`), so in the
{{judge.counts.unmasked.sympy.strict.from_bridge:,}} / {{judge.counts.masked.sympy.strict.from_bridge:,}} /
{{judge.counts.external.sympy.strict.from_bridge:,}} judged rows whose input holds a root of odd
index or of an index that is no integer, the judged input writes every root as that power,
`pow(x, 1/n)`; every other input is judged as it stands. One reading of constants holds for
SymPy's answers and SimpliPy's: a constant of the input takes any value, and a constant of the
answer is fitted to it (SymPy's constants are written back as such); where the judge cannot fit
an answer's constants, it reaches no answer. Every number of an answer is read as the exact
value of its double: a number SymPy or SimpliPy computed (`0.1*3` written as
`0.30000000000000004`) is judged as written, not as the computation it came from.
SimpliPy's own answers are judged the same way, from the input as it stands, as the control.
This reading refuses some of SimpliPy's own answers as well, so the control's counts stand
beside SymPy's. These refusals come from float64's rounding of a regrouped expression or from
the judge's own search: a zero's sign on a region, a divisor float64 rounds to an exact zero
on one side only, an argument rounded onto the edge of a function's domain on one side only
(`acosh` at 1, `asin` at -1), a large argument of a periodic function rounded differently
(`cos` of 10^10), a value that underflows on one side only, a number computed from several
others, and, where the answer holds constants, a constant of the answer the judge's search
sets to another value than the input's. An answer equal to its input token for
token is no rewrite and is not judged ("unchanged"). A rewrite is undecided, not refused, where
its judgment runs past {{judge.meta.timeout_s:.0f}} s, reaches no answer, or would refuse it only
because one of the judge's checks could not be finished (SimpliPy's own monitor refuses such a
rewrite as it stands, to be safe; it is not counted as refused here); the second table below
counts the reasons. Censored, unchanged, allowed, refused and undecided answers add up to the
rows; shares are of the answers, censored rows aside. The column
"refused, value changed at a named point" counts the refusals with a point the judge names
where the input evaluates in float64 to a finite value, no operation leaving float64's range,
and SymPy's or SimpliPy's answer there is infinite or undefined, or differs by more than the
judge's agreement of 8 units in the last place at a point where the judge refutes the rewrite
over the reals. Points where the input is undefined (an answer may take any value there),
infinite, or out of float64's range (where the agreement does not apply) are not counted:
{{judge.counts.unmasked.sympy.strict.refused_excluded_only:,}} / {{judge.counts.masked.sympy.strict.refused_excluded_only:,}} /
{{judge.counts.external.sympy.strict.refused_excluded_only:,}} of SymPy's `strict` refusals and
{{judge.counts.unmasked.strict.strict.refused_excluded_only:,}} / {{judge.counts.masked.strict.strict.refused_excluded_only:,}} /
{{judge.counts.external.strict.strict.refused_excluded_only:,}} of SimpliPy's show a change only
there. The other refusals show no change at the judge's points: values apart only where the
reals hold or the judge reaches no answer over the reals (float64's rounding of a rearranged
expression), an infinity's or a zero's sign, or values within that agreement. Before any answer,
a gate runs through the same pipeline: `sqrt(x0^2) -> x0` must be refused in `strict`,
`log(x0^2) -> 2*log(x0)`, `sin(x0) -> x0` and `C*x0 -> x0^2` in both modes, and
`x0 + x0 -> 2*x0` and `C1*x0 + C2*x0 -> C*x0` allowed in both; any other verdict voids the
measurement.

{{@judge_table}}

¹ Refusals of a computed number's spelling alone (below) not counted.

Why answers are undecided, by reason (each undecided answer counted once):

{{@judge_undecided_table}}

"Ran past the time limit": the judgment did not finish in {{judge.meta.timeout_s:.0f}} s.
"No values found for the answer's constants": the answer holds constants, and the judge's search
found no values of them at which to check the answer against the input, so it neither confirms
nor refutes the rewrite. "Region check not finished": the judge could not finish deciding
whether the two sides differ on a region of inputs rather than at isolated points (its interval
search reached its depth or work limit). "Other": the judge could not read the rewrite, or
reached no answer for another reason.

Of SymPy's answers `strict` refuses, {{judge.counts.unmasked.sympy.strict.refused_from_bridge:,}} /
{{judge.counts.masked.sympy.strict.refused_from_bridge:,}} / {{judge.counts.external.sympy.strict.refused_from_bridge:,}}
are judged from an input whose roots are written as powers
({{judge.counts.unmasked.sympy.strict.refused_value_change_from_bridge:,}} /
{{judge.counts.masked.sympy.strict.refused_value_change_from_bridge:,}} /
{{judge.counts.external.sympy.strict.refused_value_change_from_bridge:,}} of them in the column
above), and {{judge.counts.unmasked.sympy.strict.refused_new_number:,}} /
{{judge.counts.masked.sympy.strict.refused_new_number:,}} / {{judge.counts.external.sympy.strict.refused_new_number:,}}
spell a number the input does not ({{judge.counts.unmasked.strict.strict.refused_new_number:,}} /
{{judge.counts.masked.strict.strict.refused_new_number:,}} / {{judge.counts.external.strict.strict.refused_new_number:,}}
of SimpliPy's `strict` refusals). Each refused answer is judged again with every number it
computed written back as the part of the input made of numbers alone that has the same double
(`0.30000000000000004` as `0.1*3`, a 17-digit literal of the input as written there):
{{judge.counts.unmasked.sympy.strict.refused_fold_only:,}} / {{judge.counts.masked.sympy.strict.refused_fold_only:,}} /
{{judge.counts.external.sympy.strict.refused_fold_only:,}} of SymPy's `strict` refusals and
{{judge.counts.unmasked.strict.strict.refused_fold_only:,}} / {{judge.counts.masked.strict.strict.refused_fold_only:,}} /
{{judge.counts.external.strict.strict.refused_fold_only:,}} of SimpliPy's are then allowed: the
number's spelling alone was refused. Without them, the refusals whose value changes at a named
point are {{judge.counts.unmasked.sympy.strict.refused_value_change_not_fold_share:pct}} /
{{judge.counts.masked.sympy.strict.refused_value_change_not_fold_share:pct}} /
{{judge.counts.external.sympy.strict.refused_value_change_not_fold_share:pct}} of SymPy's answers
and {{judge.counts.unmasked.strict.strict.refused_value_change_not_fold_share:pct}} /
{{judge.counts.masked.strict.strict.refused_value_change_not_fold_share:pct}} /
{{judge.counts.external.strict.strict.refused_value_change_not_fold_share:pct}} of SimpliPy's in
`strict`. Among the rows SymPy made smaller, `strict` refuses
{{judge.counts.unmasked.sympy.strict.wins_refused_share:pct}} / {{judge.counts.masked.sympy.strict.wins_refused_share:pct}} /
{{judge.counts.external.sympy.strict.wins_refused_share:pct}}. Some of SymPy's answers `strict`
refuses whose value changes at a point the judge names, each with the input as judged, that
point and both sides' doubles there, evaluated by SimpliPy's evaluator:

{{@judge_examples}}

![ECDF, masked corpus](../assets/benchmarks/ecdf_masked_raw.png)

Full panels: [unmasked](../assets/benchmarks/ecdf_unmasked.png) ·
[masked](../assets/benchmarks/ecdf_masked_raw.png) ·
[external](../assets/benchmarks/ecdf_external.png) ·
[search budget](../assets/benchmarks/ecdf_effort_sweep.png)
