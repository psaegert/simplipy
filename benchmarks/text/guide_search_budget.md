What the search buys, on the [published benchmark](#performance)'s unmasked corpus
(simplipy {{meta.simplipy}} with `{{meta.engine}}`; {{meta.rows.unmasked:,}} symbolic-regression
inputs; output price over input price, both
priced by `complexity()`, the one measure of the benchmark): in `strict` the mean ratio is {{stats.sweep.strict_e0.mean:.4f}} with
the search off (`effort=0`), {{stats.sweep.strict_e4.mean:.4f}} with it capped at 4 candidate
descents (`effort=4`, the default before 0.15) and {{stats.sweep.strict.mean:.4f}} at the default
call, and the strictly simplified answers are {{stats.sweep.strict_e0.wins:.1%}},
{{stats.sweep.strict_e4.wins:.1%}} and {{stats.sweep.strict.wins:.1%}}, at a median of
{{stats.sweep.strict_e0.t_p50_us:,.0f}}, {{stats.sweep.strict_e4.t_p50_us:,.0f}} and
{{stats.sweep.strict.t_p50_us:,.0f}} µs per call. In `permissive` the search moves the mean
ratio from {{stats.sweep.permissive_e0.mean:.4f}} to {{stats.sweep.permissive.mean:.4f}} and the
strictly simplified answers from {{stats.sweep.permissive_e0.wins:.1%}} to
{{stats.sweep.permissive.wins:.1%}}, at a median of {{stats.sweep.permissive_e0.t_p50_us:,.0f}}
and {{stats.sweep.permissive.t_p50_us:,.0f}} µs per call. The default call's allowance binds on
{{arms.unmasked/strict.allowance_bound:,}} of these inputs in `strict` and
{{arms.unmasked/permissive.allowance_bound:,}} in `permissive`
([figure](../assets/benchmarks/ecdf_effort_sweep.png)).

