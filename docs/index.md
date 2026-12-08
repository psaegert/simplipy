# SimpliPy

SimpliPy simplifies mathematical expressions at corpus scale: millions of
machine-generated expressions in symbolic-regression and ML-training
pipelines, where per-expression cost is multiplied by the size of the dataset.

One rule drives the engine. Expressions are canonicalized into flat AC bags
with exact rational arithmetic, and a rewrite is applied only when it moves the
expression strictly down one fixed order: first by its
[description length](guides/description-length.md) μ, then, between two forms
of equal μ, by a canonical order. Termination, loop-freedom and
never-worse-than-input (in μ, as the mode reads the input) follow from that
rule, and idempotence wherever a call runs to its fixpoint (see the
[formal specification](formal.md#5-the-reduction-ordering)); one known
kind of answer breaks a cost guarantee in 0.15, and a fix is coming soon
([the exceptions](guides/simplify.md#known-exceptions)). In `strict`, the default mode, each
step either keeps float64's value within rounding or is an identity over the reals that keeps
each value's kind; the answer as a whole is not promised to evaluate like the input in float64
(`log(exp(x0))` is `x0`, `floor(1 - exp(-200))` is `0`;
[what `strict` promises](guides/simplify.md#what-strict-mode-does-and-does-not-promise)).

Tokens are parsed straight into the
canonical state (interned ids in flat bags) and serialized straight back
out, with no round trip through a general CAS object model. SimpliPy is the
expression-engine used for
[symbolic-data](https://github.com/psaegert/symbolic-data),
[flash-ansr](https://github.com/psaegert/flash-ansr),
and [srbf](https://github.com/psaegert/srbf).

```python
import simplipy as sp

engine = sp.SimpliPyEngine.load("acj-4-llm_0.15", install=True)

engine.simplify('x3 * sin(<constant> + 1) / (x3 * x3)')
# -> '<constant>/x3'
```

## Where to go

- **Coming from 0.14?** — [Upgrading to 0.15](upgrading.md): what changes in
  answers, prices, rule files and names, and what to do about it.
- **Use it** — [Getting started](getting-started.md), then the guides:
  [simplifying](guides/simplify.md),
  [description length](guides/description-length.md), [artifacts](guides/artifacts.md),
  [masking](guides/masking.md), [trust](guides/trust.md),
  [mining](rules.md), [verifying](guides/verify.md).
- **Look it up** — the [API reference](api.md), the
  [compatibility policy](compatibility.md), the
  [environment variables](environment.md).
- **Check the claims** — the formal specification of the
  [engine](formal.md), and
  [environment qualification](method/environment-qualification.md): what
  "reproducible" means on real machines, stated precisely.