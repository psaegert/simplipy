<h1 align="center" style="margin-top: 0px;">SimpliPy:<br>Efficient Simplification of Mathematical Expressions</h1>

<div align="center">

[![PyPI version](https://img.shields.io/pypi/v/simplipy.svg)](https://pypi.org/project/simplipy/)
[![PyPI license](https://img.shields.io/pypi/l/simplipy.svg)](https://pypi.org/project/simplipy/)
[![Documentation Status](https://readthedocs.org/projects/simplipy/badge/?version=latest)](https://simplipy.readthedocs.io/en/latest/?badge=latest)

</div>

<div align="center">

[![pytest](https://github.com/psaegert/simplipy/actions/workflows/pytest.yml/badge.svg)](https://github.com/psaegert/simplipy/actions/workflows/pytest.yml)
[![quality checks](https://github.com/psaegert/simplipy/actions/workflows/pre-commit.yml/badge.svg)](https://github.com/psaegert/simplipy/actions/workflows/pre-commit.yml)
[![CodeQL Advanced](https://github.com/psaegert/simplipy/actions/workflows/codeql.yaml/badge.svg)](https://github.com/psaegert/simplipy/actions/workflows/codeql.yaml)


</div>

# Publications
- Saegert & Köthe 2026, _Breaking the Simplification Bottleneck in Amortized Neural Symbolic Regression_ (ICML 2026) [https://arxiv.org/abs/2602.08885](https://arxiv.org/abs/2602.08885)


# Usage

```sh
pip install simplipy
```

> The compiled Rust extension (`simplipy._core`) is **required**: the inline phase (`simplify`,
> conversions, validation) runs on it exclusively, and there is no pure-Python fallback. Prebuilt
> wheels are published for Linux (x86_64/aarch64), macOS (x86_64/arm64) and Windows (x64) on
> CPython ≥ 3.12, so `pip install simplipy` does not compile anything for most users. Installing
> from the **source distribution** (an unsupported platform, or `--no-binary`) requires a Rust
> toolchain (`rustup`, MSRV 1.83). If the extension is missing at runtime, constructing an engine
> raises `ImportError`.

```python
import simplipy as sp

engine = sp.SimpliPyEngine.load("acj-4-llm_0.16", install=True)   # the published default rule set

# Simplify infix expressions
engine.simplify('x3 * sin(<constant> + 1) / (x3 * x3)')
# > '<constant>/x3'

# Simplify prefix expressions
engine.simplify(('/', '<constant>', '*', '/', '*', 'x3', '<constant>', 'x3', 'log', 'x3'))
# > ('/', '<constant>', 'log', 'x3')
```

`simplify` only **simplifies**: it answers in the form it was given -- a `str` in, a `str`
out; explicit binary prefix in, explicit binary prefix out; the engine's native **tagged**
form in (n-ary `+`/`*` bags are delimited: `<add> ... </add>`, `<mul> ... </mul>`), tagged
out. To change the NOTATION, convert -- `to_infix` / `to_prefix` / `to_tagged` are pure
syntactic conversions that never simplify -- and compose the two:

```python
expr = ('/', '<constant>', '*', '/', '*', 'x3', '<constant>', 'x3', 'log', 'x3')

engine.to_infix(engine.simplify(expr))       # simplify, then render
# > '<constant> / log(x3)'

engine.simplify(engine.to_tagged(expr))      # convert, then simplify: the tagged answer
# > ['<mul>', '<constant>', '<div>', 'log', 'x3', '</mul>']
```

`simplify(expr, mode=...)` takes `'strict'`, the default, for outputs evaluated in float64. Each
step either keeps float64's value within rounding or is an identity over the reals that keeps
each value's kind; the answer as a whole is not promised to evaluate like the input in float64
(`log(exp(x0))` is `x0`, where float64 gives `inf` past x0 = 709.78, and `floor(1 - exp(-200))`
is `0`, where float64 gives 1). Or it takes `'permissive'`, for training-corpus
canonicalisation, which reads the reals' values and promises per rule. The `real` mode is
retired: naming it raises.

`strict`'s rules are certified against float64 as the libm of the host that mined them computes
it; each rule file's provenance sidecar records that host and its libm (for `acj-4-llm_0.16`:
solomon, glibc 2.39, and `environment.libm_fingerprint`). A host whose libm rounds a function
differently can disagree with a rule at isolated points: glibc 2.43 gives `acosh(cosh(1.0))` =
0.9999999999999999, so float64's `floor(acosh(cosh(1)))` is 0 there, while the rule
`floor(acosh(cosh(x))) -> floor(abs(x))` gives 1. Loading such a file on a host whose libm has
another fingerprint than the one its sidecar records warns once (a `RuntimeWarning`), naming both
fingerprints; the engine loads.

## Normalization

The root-exported `to_skeleton`, `to_expression`, and `normalize_variable_token`
helpers (also available as `simplipy.normalization`) canonicalize an expression so
that two expressions that are "the same" up to variable renaming / constant values
compare equal. Each takes all three forms (infix `str`, explicit prefix, tagged)
and returns the one it was given; the canonicalization runs through the engine's
internal state, so the answer does not depend on the dialect you passed.

```python
import simplipy as sp

# Skeleton form: variables -> x{n}, EVERY numeric literal -> <constant>
sp.to_skeleton(['+', 'v1', '2.5'], engine)
# > ['+', 'x1', '<constant>']

# Expression form: variables canonicalized, numeric values kept
sp.to_expression(['+', 'V1', '3'], engine)
# > ['+', 'x1', '3']

# Classify / canonicalize a single token -> (normalized_token, is_variable)
sp.normalize_variable_token('X3')
# > ('x3', True)
sp.normalize_variable_token('sin')
# > ('sin', False)
```

More examples can be found in the [documentation](https://simplipy.readthedocs.io/).

Coming from 0.15 or 0.14? [Upgrading to 0.16](https://simplipy.readthedocs.io/en/latest/upgrading/) lists what
changes (rule files, mode names, answers and prices) and what to do about each.

# Performance

On a 65,536-expression symbolic-regression benchmark, paired per row against SymPy's `simplify` (under a 1 s cap, timed from building the SymPy expression), each row timed alone on one pinned core, SimpliPy 0.16.0's default engine and call (`acj-4-llm_0.16`, `strict`):

| Measure (↓ lower is better, ↑ higher is better) | SimpliPy (the row's objective) | SymPy (the row's objective) |
|---|---:|---:|
| Mean size ratio ↓ | 0.969 | 1.110 |
| Expressions strictly simplified ↑ | 31.2% | 18.1% |
| Expressions made bigger ↓ | 0.0% | 45.3% |
| Median time per expression ↓ | 335 µs | 65.9 ms |
| Median per-row speedup over SymPy ↑ | 208× | 1× |
| Answers refused by SimpliPy's `strict` judge¹ ↓ | 6.7% | 19.3% |
| Refused, and the value changes at a point the judge names² ↓ | 2.0% | 7.9% |
| Answers the judge does not decide³ (info only) | 61.1% | 55.8% |

SymPy's rows that hit the cap or answer outside SimpliPy's language (10.9%) score a ratio of 1 and are not judged; its median time covers the rows it finished.

¹ The share of the answers (on a random sample drawn before the judgment (seed 20261202, the same rows for every arm): 2,048 of the 65,536 rows of the unmasked SR prior, 2,048 of the 65,536 rows of the masked SR prior, all 600 rows of the external set; an answer equal to its input is no rewrite and is not judged) that SimpliPy's rule judge refuses in its `strict` reading of the rewrite input → answer; SymPy's rewrite is judged from the input as SymPy received it (a root as the power `x**(1/n)`). It allows a rewrite where float64's values of the two sides agree within rounding, or where the identity holds over the reals and float64 gives both sides the same kind of value (both finite, the same infinity, or both undefined); each number is read as the exact value of its double. Where the judge reaches no decision, the answer is undecided, not refused. This is SimpliPy's float64 reading over the reals, not SymPy's own semantics, and it refuses some of SimpliPy's own answers too.

² Refusals with a point the judge names where the input evaluates in float64 to a finite value, no operation leaving float64's range, and the answer there is infinite or undefined, or differs by more than the judge's agreement of 8 units in the last place at a point where the judge refutes the rewrite over the reals. Not counted: points where the input is undefined (an answer may take any value there), infinite or out of range, and the refusals of a computed number's spelling alone (allowed once each number the answer computed is written as the part of the input with the same double).

³ The share of the answers neither allowed nor refused: the judgment ran past 60 s, reached no answer, or could not finish one of its checks. The [guide](https://simplipy.readthedocs.io/en/stable/guides/simplify/) counts the reasons.

![Compression on the SR benchmark](docs/assets/benchmarks/ecdf_readme.png)

Full results, figures, and methodology: [simplify guide](https://simplipy.readthedocs.io/en/stable/guides/simplify/) · [paper](https://arxiv.org/abs/2602.08885).

# Development

## Setup
To set up the development environment, run the following commands:

```sh
pip install -e .[dev]
pre-commit install
```

## Tests

Test the package with `pytest`:

```sh
pytest tests --cov src --cov-report html
```

or to skip integration tests,

```sh
pytest tests --cov src --cov-report html -m "not integration"
```

# Citation
```bibtex
@inproceedings{saegert2026breakingsimplificationbottleneckamortized,
  title   = {Breaking the Simplification Bottleneck in Amortized Neural Symbolic Regression},
  author  = {Paul Saegert and Ullrich Köthe},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year    = {2026},
  eprint  = {2602.08885},
  archivePrefix =  {arXiv},
  primaryClass  = {cs.LG},
  url     = {https://arxiv.org/abs/2602.08885},
}

% Optionally
@software{simplipy-2026,
    author = {Paul Saegert},
    title = {Efficient Simplification of Mathematical Expressions},
    year = 2026,
    publisher = {GitHub},
    version = {0.16.1},
    url = {https://github.com/psaegert/simplipy}
}
```
