# Environment qualification

"Byte-deterministically reproducible" is a claim about a machine, not just a
mine configuration. This page states exactly which environment facts qualify
a mined artifact, why they must, and how two artifacts are compared.

## The libm dependence, measured

The engine's transcendental constant folds (`exp`, `log`, `cosh`, …) go
through the **system libm**, which resolves on the running machine. Two
correct, standards-conforming libms may round a handful of values one ulp
apart — and a one-ulp difference at a fold is enough to change what the miner
can prove. This is not hypothetical; it is measured:

> `acosh(cosh(1.0))` is `0.9999999999999999` on glibc 2.43 and `1.0` on glibc
> 2.39, the publish host's. A judgment that reads that value can come out
> differently on the two hosts (`floor(acosh(cosh(x))) -> floor(abs(x))` holds
> in float64 on one and not on the other), and only the environment record
> makes the difference attributable.

Nor is it always a handful: one build of the core, run on glibc 2.39 and on
glibc 2.43 over the same arguments, gives different bits for `asinh`, `atanh`,
`acosh` and `erf` at many of them, by one or two ulp.

The exact-rational core is unaffected (rational arithmetic has no libm); the
qualification is about the fold path and the numeric confirmation/judging
stages.

## Complex arithmetic in the Bessel functions

`besselj`, `bessely` and `besselk` evaluate in float64 as the C++ they port
(scipy's AMOS code), and part of that computation is complex. C leaves the
product and quotient of two complex numbers to runtime routines, `__muldc3` and
`__divdc3`, and runtimes differ between machines in the last bits of a
quotient. The engine calls none of them: the core computes both itself, with
the algorithms of GCC's runtime (C99 Annex G's product, Smith's quotient with
the scaling of Baudin and Smith, 2012), so their complex products and quotients
give the same bits on every platform (their elementary functions, `exp`, `log`
and the complex `cexp`, `clog`, `csqrt`, `csinh`, `ccosh` and `cabs`, are still
the platform's libm, so their values are not: see the end of this section).
Against GCC's runtime on Linux, 29 million operand sets
per function, drawn to reach every branch (ordinary, subnormal and huge parts,
zero divisors, infinite and NaN parts, both orientations), give the same values;
a NaN may carry another operand's sign and payload, which no value reads.
(`erfc` and `besseli`, scipy's Cephes code, compute in real arithmetic.)

scipy's compiled kernels call the platform's routines, so where those compute
otherwise, the engine's Bessel values differ from that platform's scipy in the
last bits:

| Platform (info only) | scipy's compiled kernels call (info only) | The engine against that scipy (info only) |
|---|---|---|
| Linux (x86_64, aarch64) | the system's libgcc | identical values where libgcc computes as GCC 15.2's and 16's do |
| macOS (x86_64, arm64) | LLVM's on x86_64 (the system's); none on arm64 | LLVM's quotient rounds differently (its product gives identical values), so the values differ in the last bits |
| Windows (x64) | libgcc's, linked into scipy's build | identical values where the runtime scipy's build links computes as GCC 15.2's and 16's do |

`bessely` and `besselk` call the same product and quotient as `besselj`; their
identity with scipy is measured on Linux. A fold of one of these functions no
longer depends on the platform's runtime; it depends on the platform through
the libm, as every fold does (above).

## What the sidecar records

Every mine writes a provenance sidecar (`rules.json.provenance.json`)
recording, alongside the mine parameters and the core build stamp:

- **The environment**: python, platform, machine, libc, and the
  numpy/scipy/mpmath versions.
- **The `libm_fingerprint`**: a sha256 digest over a fixed battery of 57
  probes (the elementary functions, `erf`, `erfc`, `atan2` and the Bessel
  functions, each in the regimes its code takes) evaluated **through the deployed folding path** — not through a
  separately-linked libm, so the fingerprint measures the code path that
  actually minted the artifact. Two sidecars are comparable-or-not by
  inspecting one field.
- **The soundness state**: every `SIMPLIPY_*` variable set during the mine,
  recorded verbatim (no variable changes what the core mines, certifies or
  serves, so `simplipy verify-mine` requires this record to be empty; see
  [environment variables](../environment.md)), and the interval layer's
  fail-closed miss counters.
- **The measure fingerprint**: the μ constants and probe values with a
  digest, so artifacts mined under different reduction orderings are
  distinguishable from provenance alone.

## The reference environment

Every rule file published for 0.15 and 0.16 is mined in one environment: Ubuntu 24.04
(glibc 2.39), CPython 3.13.13, numpy 2.5.4, scipy 1.18.1 and mpmath 1.4.1, on
x86_64. Each sidecar records it, with the libm fingerprint, and a mine refuses to
resume from a checkpoint written in another environment. A mine split across
machines runs every part in this environment.

## What the qualification means in practice

- A re-mine from an artifact's `mine.yaml` is promised byte-identical **only
  on an environment matching the sidecar** — same fingerprint, same
  versions, no `SIMPLIPY_*` variable recorded.
- On load, the engine cross-checks the artifact's recorded measure
  fingerprint against its own and warns on mismatch — a served ruleset is
  never silently re-interpreted under a different ordering. It also compares
  the strict file's recorded libm fingerprint with the host's and warns on a
  mismatch (a `RuntimeWarning`, once per process and file): those rules were
  certified against another libm's float64 values, so a few strict answers
  may differ from the host's float64 evaluation. The engine loads either way.
- Verification verdicts (`simplipy.verify`) inherit the same qualification:
  a judge running on a different libm may resolve a borderline witness
  differently. `verify-mine` of `acj-4-llm_0.16`'s strict file, mined on
  glibc 2.39, refuses 3 of its 3,963 rules on glibc 2.43, which gives
  `acosh(cosh(1.0))` = 0.9999999999999999 (float64's `floor(acosh(cosh(1)))` is 0
  there, while the rule `floor(acosh(cosh(x))) -> floor(abs(x))` gives 1); on glibc 2.39,
  the libm the sidecars record, both files pass every gate. The judge's arbitrary-precision contract evaluator narrows
  this to the deployed-check comparisons; refusals (the fatal buckets) are
  the honest answer where evaluation itself is environment-marginal.

The [formal treatment](../formal.md) covers the measure and the certificate
system this qualification protects.
