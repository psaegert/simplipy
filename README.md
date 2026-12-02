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

engine = sp.SimpliPyEngine.load("acj-4-llm_0.15", install=True)   # the published default rule set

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
it; each rule file's provenance sidecar records that host and its libm (for `acj-4-llm_0.15`:
solomon, glibc 2.39, and `environment.libm_fingerprint`). A host whose libm rounds a function
differently can disagree with a rule at isolated points: glibc 2.43 gives `acosh(cosh(1.0))` =
0.9999999999999999, so float64's `floor(acosh(cosh(1)))` is 0 there, while the rule
`floor(acosh(cosh(x))) -> floor(abs(x))` gives 1. Comparing the fingerprint at load is coming soon.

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

Coming from 0.14? [Upgrading to 0.15](https://simplipy.readthedocs.io/en/latest/upgrading/) lists what changes
(rule files, mode names, answers and prices) and what to do about each.

# Performance

<!-- TO BE RE-MEASURED after the re-mine: the table and the figure below were measured
     with acj-5-4-llm at effort=4 under 0.14.x; re-run the benchmark for 0.15.0. -->
On a 65,536-expression symbolic-regression benchmark, paired per-row against SymPy's `simplify` (serial single-core, 1 s cap):

| | SimpliPy | SymPy |
|---|---:|---:|
| Mean size ratio (lower is better) | **0.97** | 1.09 |
| Expressions strictly simplified | 13.2% | 22.3% |
| Expressions made bigger | **0.00%** | 45.1% |
| Median per-row speedup | **≈260×** | 1× |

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
<!-- RELEASE: set `version = {0.15.0}` in the @software entry below at the 0.15.0 tag. -->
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
    version = {0.14.0},
    url = {https://github.com/psaegert/simplipy}
}
```
