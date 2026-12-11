
On a {{meta.rows.unmasked:,}}-expression symbolic-regression benchmark, paired per row against SymPy's `simplify` (under a 1 s cap, timed from building the SymPy expression), each row timed alone on one pinned core, SimpliPy {{meta.simplipy}}'s default engine and call (`{{meta.engine}}`, `strict`):

| Measure (↓ lower is better, ↑ higher is better) | SimpliPy (the row's objective) | SymPy (the row's objective) |
|---|---:|---:|
| Mean size ratio ↓ | {{stats.unmasked.strict.ratio_mean:.3f}} | {{stats.unmasked.sympy.ratio_mean:.3f}} |
| Expressions strictly simplified ↑ | {{stats.unmasked.strict.wins:.1%}} | {{stats.unmasked.sympy.wins:.1%}} |
| Expressions made bigger ↓ | {{stats.unmasked.strict.bigger:pct}} | {{stats.unmasked.sympy.bigger:pct}} |
| Median time per expression ↓ | {{stats.unmasked.strict.t_p50_us:,.0f}} µs | {{stats.unmasked.sympy.t_p50_ms:,.1f}} ms |
| Median per-row speedup over SymPy ↑ | {{stats.unmasked.strict.paired_speedup.median:,.0f}}× | 1× |
| Answers refused by SimpliPy's `strict` judge¹ ↓ | {{judge.counts.unmasked.strict.strict.refused_share:pct}} | {{judge.counts.unmasked.sympy.strict.refused_share:pct}} |
| Refused, and the value changes at a point the judge names² ↓ | {{judge.counts.unmasked.strict.strict.refused_value_change_not_fold_share:pct}} | {{judge.counts.unmasked.sympy.strict.refused_value_change_not_fold_share:pct}} |
| Answers the judge does not decide³ (info only) | {{judge.counts.unmasked.strict.strict.undecided_share:pct}} | {{judge.counts.unmasked.sympy.strict.undecided_share:pct}} |

SymPy's rows that hit the cap or answer outside SimpliPy's language ({{stats.unmasked.sympy.censored_ratio_share:.1%}}) score a ratio of 1 and are not judged; its median time covers the rows it finished.

¹ The share of the answers (on {{@judge_scope}}; an answer equal to its input is no rewrite and is not judged) that SimpliPy's rule judge refuses in its `strict` reading of the rewrite input → answer; SymPy's rewrite is judged from the input as SymPy received it (a root as the power `x**(1/n)`). It allows a rewrite where float64's values of the two sides agree within rounding, or where the identity holds over the reals and float64 gives both sides the same kind of value (both finite, the same infinity, or both undefined); each number is read as the exact value of its double. Where the judge reaches no decision, the answer is undecided, not refused. This is SimpliPy's float64 reading over the reals, not SymPy's own semantics, and it refuses some of SimpliPy's own answers too.

² Refusals with a point the judge names where the input evaluates in float64 to a finite value, no operation leaving float64's range, and the answer there is infinite or undefined, or differs by more than the judge's agreement of 8 units in the last place at a point where the judge refutes the rewrite over the reals. Not counted: points where the input is undefined (an answer may take any value there), infinite or out of range, and the refusals of a computed number's spelling alone (allowed once each number the answer computed is written as the part of the input with the same double).

³ The share of the answers neither allowed nor refused: the judgment ran past {{judge.meta.timeout_s:.0f}} s, reached no answer, or could not finish one of its checks. The [guide](https://simplipy.readthedocs.io/en/stable/guides/simplify/) counts the reasons.

![Compression on the SR benchmark](docs/assets/benchmarks/ecdf_readme.png)

Full results, figures, and methodology: [simplify guide](https://simplipy.readthedocs.io/en/stable/guides/simplify/) · [paper](https://arxiv.org/abs/2602.08885).

