"""The published SimpliPy-vs-SymPy benchmark, end to end.

Protocol (pre-registered; docs/guides/simplify.md states it alongside the results).

Machine and layout: an otherwise idle machine (the published numbers: an AMD Ryzen 9 9950X,
16 cores, each core's second hardware thread left idle), BLAS and Rayon thread caps at 1. For each
corpus the SymPy leg runs first, in a supervised process pool (pebble) of one worker per core
named by ``--sympy-cores``, each worker pinned to its own core. The SimpliPy arms run after it, in
the main process, one after another, pinned to the one core named by ``--simplipy-core``, while
nothing else of the benchmark runs.

Arms: SimpliPy's default engine, ``acj-4-llm_0.16`` at the manifest revision
``simplipy.DEFAULT_ENGINE_REVISION`` pins, installed and loaded as a user does
(``SimpliPyEngine.load(install=True)``, a fresh engine per arm).

    strict        engine.simplify(row): the shipped default (mode 'strict', the default call)
    permissive    engine.simplify(row, mode='permissive'), the default call
    sympy         SymPy 1.14.0's simplify() under a 1 s cap

The default call (``effort=None``) searches until a round finds nothing or the work allowance
its input's size sets is spent. The unmasked leg adds the search-budget sweep, which shows what
that search buys: ``strict_e0`` (``effort=0``: the rewrite chain alone, no search),
``strict_e4`` (``effort=4``: the search capped at 4 candidate descents, the default before 0.15)
and ``permissive_e0``.

Corpora resolve through the symbolic-data artifact registry (``resolve("bench-nv25")``): the
v25 SR training prior (seed 20260830, n = 65,536), the same prior under the engine mask policy
'all' (n = 65,536), and an external neutral problem set (SOOSE fc/nc/wc, n = 600; every row
compiles in the engine language).

Scoring: ratio = complexity(output) / complexity(input), every arm's answers (SymPy's included)
priced by the engine's shipped ``complexity()`` in one measure, strict's, so every arm's ratio on
a row has the same denominator; lower is better. Each SimpliPy arm's ratio in its own mode's
measure (the one that mode's simplify descends) is kept beside it. SymPy is censored -- a 1 s timeout, or
an output with no spelling in the engine's language (Piecewise, sign, complex, ...) -- and
censored rows score ratio 1.0 in every mean and table stat, the charitable choice; in the ECDF
panels the censored curves end below 1.

Timing: the SimpliPy arms run in-process, single-threaded, gc off, wall clock per call, median
of REPS = 3 calls per row after a 20-row warm-up (the first call's time is kept too, as
``t_first``). The SymPy workers cap their address space at 4 GB; each row is timed inside its
worker from building the SymPy expression through ``simplify()`` (SymPy already simplifies while
it builds, and SimpliPy's clock includes reading its input), under an in-worker 1 s SIGALRM cap
over the same span with a hard pool-side timeout as backstop. After the timed calls, each default-call arm makes one untimed call per row
with ``return_status=True``: its answer must equal the timed answer, and the call says whether
the work allowance bound (``allowance_bound``).

SymPy bridge: each ``<constant>`` occurrence becomes a distinct real Symbol (C1, C2, ... in
order), variables are real Symbols. ``rootn(x, n)`` maps to ``x**Rational(1, n)`` (``x**(1/n)``
for an index that is no integer literal); principal-branch semantics differ on x < 0 for odd
roots, so the judge leg judges SymPy's rewrite from that power (below).

THE JUDGE LEG (``--judge``, a separate run after the timed legs, from their results checkpoint,
so it never touches a timing). Each rewrite input -> answer is judged by SimpliPy's rule judge
as a whole answer, as its monitor judges each answer of the deployed engine
(``simplipy.verify._monitor.judge_pair``, the judgment ``simplipy.verify.monitor_ruleset`` runs,
here with no engine, so no step of SimpliPy's is traced): the rule judge's judgment of the rule
input -> answer (``_contract.judge_rule``, which ``verify_rule`` returns and the miner and
``verify`` certify rules with), the input's limit not read (a whole answer is no step), read in
each mode as an answer is read (``strict``: float64's two values agree within rounding, or the
identity holds over the reals with float64 giving both sides the same kind of value, a zero's
sign read where an operation reads it, and so not at the root, where no operation reads it;
``permissive``: the reals' values at float resolution, strict's reading included, and
permissive's named steps): allowed, refused, or undecided. Undecided: no judgment (a judgment
over ``--judge-timeout`` seconds, an error), no answer in the mode (the monitor's UNSCORED), or
a refusal where the reals' verdict is no decision (the monitor's own list,
``_monitor._REALS_UNDECIDED``: NO-WITNESS, UNRESOLVED-COVERAGE, UNSUPPORTED-SHAPE,
JUDGE-TIMEOUT, UNDECIDED-MEASURE; the monitor refuses those as they stand, fail closed); each
undecided rewrite keeps its reason. Censored, unchanged, allowed, refused and undecided are
disjoint and sum to the rows. The worker runs ``judge_pair``'s steps for no engine once per
rewrite and reads both modes from the one judgment (``judge_pair`` judges once per mode); the
gate checks each of its readings against ``judge_pair`` itself. With no engine there is no fold
log, so no mode reads an answer's numbers as folds (steps of their own): each literal is the
exact value of its double, in SymPy's answers and SimpliPy's alike.

One reading of constants for both: SymPy's answers and SimpliPy's are judged as the judge reads
a rule, a ``<constant>`` of the input a source constant (any value), one of the answer a fitted
constant (SymPy's symbols Ck written back as ``<constant>``). Where the judge cannot fit an
answer's constants it reaches no answer (NO-WITNESS): such an answer is undecided, not refused.
SymPy's rewrite is judged from the input as handed to SymPy (``sympy_judged_pair``): where the
input holds a root the bridge hands SymPy as a power that reads differently (an odd index, or an
index that is no integer literal: ``_root_bridge``), every ``rootn A n`` is written as the power
SymPy received, ``pow A 1/n`` (``pow A inv B`` for an index B that is no integer), so both
sides are read in one semantics; where the bridge cannot write the input, the row is judged
from the input as it stands and kept out of the headline (counted). SymPy's censored rows are
not judged. The two SimpliPy arms' answers (strict and permissive at the default call; the
sweep's budgets are not judged) are judged as the control, from the input as it stands.

Each refusal is classified by the judge's own names, read off the judgment (the reals' verdict and
tier, the reals' kinds, float64's kinds), and by what the judge's points show: both sides
evaluated in float64 by SimpliPy's evaluator (``_contract.d_eval``, with its range flag on the
input) at every point the judgment names, read by the judge's float64 agreement (within 8 units in
the last place, the two zeros one value: ``_contract.compare_deployed_realised``; ``CHANGES``).
The headline counts a refusal with a point where the input evaluates in range (no operation
overflows or underflows) to a finite value and the answer is infinite or undefined (``class``), or
finite and apart beyond that agreement at a counterexample of the reals' KILL (``value``). Values
apart beyond it only at float64's own points, where the reals hold or reach no answer, are counted
apart (``value-f64``: float64's rounding of a rearranged expression lies there). The points 0.15's
semantics leave to the answer are counted apart by kind and never in the headline: the input
undefined (NaN: the answer may take any value), infinite, or out of range (the agreement does not
apply there). Refusals of answers that spell a number the input does not (a number the simplifier
computed) are counted apart too, and each refused rewrite whose computed numbers equal, as
doubles, number-only parts of the input is judged again with those numbers written as the parts
(``_restored``): a refusal the restored answer does not get is a refusal of the number's spelling
alone (``fold only``: a fold such as ``0.1*3`` written ``0.30000000000000004``, or a literal of
the input written as its double's shortest spelling), kept out of the headline. An answer equal to
its input token for token is no rewrite: it is counted as unchanged and not judged (the judge
would read the identity, at a cost). A gate that can fail runs first through the same pipeline
(``JUDGE_GATE``): known-invalid rewrites the judge must refuse and known-valid ones it must allow,
each reading also equal to ``judge_pair``'s; if any differs, the leg writes the gate's result
alone and exits 3, and the measurement is void. ``--judge-sample K`` judges a random sample of K
rows per corpus instead of every row (a corpus of K rows or fewer whole): the first K rows of a
fixed permutation of the corpus (``numpy.random.default_rng([JUDGE_SAMPLE_SEED, corpus index])``),
the same rows for every arm, so a larger K extends a smaller one's sample.

Outputs: ``benchmarks/ecdf_vs_sympy_summary.json`` (``meta``, per-arm ``arms``, the figures'
``stats`` and, after the judge leg, ``judge``) and the five figure panels under
``docs/assets/benchmarks/`` -- ecdf_readme.png, ecdf_unmasked.png, ecdf_masked_raw.png,
ecdf_external.png, ecdf_effort_sweep.png. A results pickle and the per-row arrays (untracked,
regenerable) checkpoint the timed legs; the judge leg checkpoints its judgments beside them and
resumes from them.

Usage: ecdf_vs_sympy.py [--limit N] [--out DIR] [--simplipy-core K] [--sympy-cores LIST]
                        [--rescore | --resume]
                        [--judge [--judge-cores LIST] [--judge-sample K] [--judge-timeout S]]
  --limit N           slice every corpus to its first N rows (smoke runs)
  --out DIR           write summary, figures and checkpoints to DIR (default: the repo paths
                      above)
  --simplipy-core K   pin the main process (the SimpliPy arms) to core K
  --sympy-cores LIST  one SymPy worker per listed core, each pinned to it (e.g. 1,3-15);
                      without it, SYMPY_WORKERS unpinned workers
  --rescore           rescore and redraw from the results checkpoint (no timed leg runs)
  --resume            keep the corpus legs the results checkpoint holds whole, run the rest
  --judge             the judge leg, from the results checkpoint
  --judge-cores LIST  one judge worker per listed core, each pinned to it
  --judge-sample K    judge a random sample of K rows per corpus (default: every row)
  --judge-timeout S   seconds per judgment, past which the rewrite is undecided
                      (default JUDGE_TIMEOUT_S)
"""
import argparse
import gc
import json
import os
import pickle
import re
import signal
import sys
import time

# the protocol's thread caps, before numpy loads (a launcher's own setting wins)
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

CORPUS_ARTIFACT = 'bench-nv25'
CORPUS_FILES = {
    'unmasked': 'corpus_nv25unmasked_64k.pkl',
    'masked': 'corpus_nv25masked_64k.pkl',
    'external': 'corpus_external_soose.pkl',
}
CORPORA = ('unmasked', 'masked', 'external')
#: The arms: label -> simplify() keyword arguments. A label's first part is its mode.
ARM_CALLS = {'strict': {}, 'permissive': {'mode': 'permissive'}}
#: The search-budget sweep on the unmasked leg.
SWEEP_CALLS = {'strict_e0': {'effort': 0}, 'strict_e4': {'effort': 4},
               'permissive_e0': {'mode': 'permissive', 'effort': 0}}
DEFAULT_CALLS = ('strict', 'permissive')  # the arms that make the default call
REPS = 3
WARMUP_ROWS = 20
SYMPY_TIMEOUT_S = 1.0
SYMPY_BACKSTOP_S = SYMPY_TIMEOUT_S + 1.5
SYMPY_WORKERS = 24  # without --sympy-cores
SYMPY_RLIMIT_AS = 4 << 30  # per-worker address-space cap, bytes
RESULTS_PKL_NAME = 'ecdf_vs_sympy_results.pkl'
ARRAYS_NAME = 'ecdf_vs_sympy_arrays.npz'
SUMMARY_NAME = 'ecdf_vs_sympy_summary.json'

JUDGE_PKL_NAME = 'ecdf_vs_sympy_judgments.pkl'
#: every SimpliPy answer the judge does not allow in its own mode, in full (the summary keeps the
#: counts and the first few)
CONTROL_NAME = 'ecdf_vs_sympy_control.json'
JUDGE_TIMEOUT_S = 60.0
JUDGE_RLIMIT_AS = 3 << 30
JUDGE_SAMPLE_SEED = 20261202
JUDGE_WORKERS = 4  # without --judge-cores
JUDGE_MODES = ('strict', 'permissive')
#: The gate: rewrites in the form SymPy's answers arrive in (``sympy_judged_pair``: `<constant>`
#: leaves on both sides, read as a rule), each with the verdicts the judge must give. A verdict
#: that differs voids the measurement.
JUDGE_GATE = (
    ('sqrt(x0^2) -> x0', 'rootn pow x0 2 2', 'x0', {'strict': 'refused'}),
    ('log(x0^2) -> 2*log(x0)', 'log pow x0 2', '* 2 log x0',
     {'strict': 'refused', 'permissive': 'refused'}),
    ('sin(x0) -> x0', 'sin x0', 'x0', {'strict': 'refused', 'permissive': 'refused'}),
    ('C*x0 -> x0^2 (an input constant takes any value)', '* <constant> x0', 'pow x0 2',
     {'strict': 'refused', 'permissive': 'refused'}),
    ('x0 + x0 -> 2*x0', '+ x0 x0', '* 2 x0', {'strict': 'allowed', 'permissive': 'allowed'}),
    ('C1*x0 + C2*x0 -> C*x0 (an answer constant is fitted)', '+ * <constant> x0 * <constant> x0',
     '* <constant> x0', {'strict': 'allowed', 'permissive': 'allowed'}),
)

ARITY = {'+': 2, '-': 2, 'neg': 1, '*': 2, '/': 2, 'abs': 1, 'inv': 1, 'pow': 2,
         'rootn': 2, 'sin': 1, 'cos': 1, 'tan': 1, 'asin': 1, 'acos': 1, 'atan': 1,
         'sinh': 1, 'cosh': 1, 'tanh': 1, 'asinh': 1, 'acosh': 1, 'atanh': 1,
         'exp': 1, 'log': 1}
VAR_RE = re.compile(r'^x(\d+)$')


def parse_cores(spec):
    """'1,3-15' -> (1, 3, 4, ..., 15); None -> None."""
    if not spec:
        return None
    cores = []
    for part in spec.split(','):
        lo, _, hi = part.partition('-')
        cores.extend(range(int(lo), int(hi or lo) + 1))
    return tuple(cores)


def _alive(pid):
    try:
        with open(f'/proc/{pid}/stat') as fh:
            return fh.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, IndexError):
        return False


def _pool_init(rlimit, cores, owners, fallback):
    """A pool worker: cap its address space, and pin it to a core of its own -- the first listed
    core no live worker holds -- or, without a core list, to every core the run started with."""
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (rlimit, rlimit))
    if not cores:
        os.sched_setaffinity(0, fallback)
        return
    pid = os.getpid()
    with owners.get_lock():
        slot = next((i for i in range(len(cores)) if owners[i] == 0 or not _alive(owners[i])),
                    pid % len(cores))
        owners[slot] = pid
    os.sched_setaffinity(0, {cores[slot]})


def make_pool(workers, rlimit, cores, fallback):
    """A pebble pool of ``workers`` workers, or of one worker per listed core, each pinned."""
    try:
        from pebble import ProcessPool
    except ImportError:
        sys.exit('the pooled legs run under pebble: pip install pebble')
    import multiprocessing
    ctx = multiprocessing.get_context('fork')
    owners = ctx.Array('i', len(cores) if cores else 1)
    return ProcessPool(max_workers=len(cores) if cores else workers, context=ctx,
                       initializer=_pool_init, initargs=(rlimit, cores, owners, fallback))


# ----------------------------------------------------------------------- sympy leg
def _to_sympy(tokens):
    """Prefix tokens -> sympy expression. Each <constant> = a fresh real Symbol C1, C2, ..."""
    import sympy as sp
    it = iter(tokens)
    counter = [0]

    def walk():
        t = next(it)
        if t in ARITY:
            args = [walk() for _ in range(ARITY[t])]
            return {
                '+': lambda a, b: a + b, '-': lambda a, b: a - b,
                '*': lambda a, b: a * b, '/': lambda a, b: a / b,
                'neg': lambda a: -a, 'inv': lambda a: 1 / a, 'abs': sp.Abs,
                'pow': lambda a, b: a ** b,
                'rootn': lambda a, b: a ** (sp.Rational(1, int(b)) if b.is_Integer
                                            else 1 / b),
                'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
                'asin': sp.asin, 'acos': sp.acos, 'atan': sp.atan,
                'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh,
                'asinh': sp.asinh, 'acosh': sp.acosh, 'atanh': sp.atanh,
                'exp': sp.exp, 'log': sp.log,
            }[t](*args)
        if t == '<constant>':
            counter[0] += 1
            return sp.Symbol(f'C{counter[0]}', real=True)
        if t.startswith('x') and t[1:].isdigit():
            return sp.Symbol(t, real=True)
        if t == 'np.pi':
            return sp.pi
        if t == 'np.e':
            return sp.E
        return sp.Rational(t) if '/' in t or '.' not in t else sp.Float(t)

    e = walk()
    try:
        next(it)
        raise ValueError('trailing tokens')
    except StopIteration:
        return e


def _from_sympy(e, names=False):
    """sympy expression -> prefix tokens in the engine's language. None = no spelling.
    A constant Symbol is ``<constant>``, or with ``names`` its own name (``C<k>``)."""
    import sympy as sp
    if e is sp.zoo or e.has(sp.zoo, sp.I, sp.Piecewise, sp.sign, sp.Heaviside,
                            sp.im, sp.re, sp.arg, sp.conjugate, sp.Min, sp.Max,
                            sp.ceiling, sp.floor, sp.gamma, sp.polygamma,
                            sp.LambertW, sp.erf, sp.Sum, sp.Integral, sp.Derivative):
        return None
    FUN = {sp.Abs: 'abs', sp.sin: 'sin', sp.cos: 'cos', sp.tan: 'tan',
           sp.asin: 'asin', sp.acos: 'acos', sp.atan: 'atan',
           sp.sinh: 'sinh', sp.cosh: 'cosh', sp.tanh: 'tanh',
           sp.asinh: 'asinh', sp.acosh: 'acosh', sp.atanh: 'atanh',
           sp.exp: 'exp', sp.log: 'log'}

    def num(r):
        """Rational/Integer -> tokens (neg-wrapped when negative; p/q one token)."""
        if r < 0:
            return ['neg'] + num(-r)
        if r.is_Integer:
            return [str(int(r))]
        return [f'{r.p}/{r.q}']

    def walk(t):
        if t is sp.pi:
            return ['np.pi']
        if t is sp.E:
            return ['np.e']
        if t is sp.oo:
            return ['float("inf")']
        if t is -sp.oo:
            return ['neg', 'float("inf")']
        if t is sp.nan:
            return ['float("nan")']
        if t.is_Integer or t.is_Rational:
            return num(t)
        if t.is_Float:
            v = float(t)
            return ['neg', repr(-v)] if v < 0 else [repr(v)]
        if t.is_Symbol:
            return ['<constant>'] if t.name.startswith('C') and not names else [t.name]
        if isinstance(t, sp.Add):
            out = []
            for _ in range(len(t.args) - 1):
                out.append('+')
            for a in t.args:
                out.extend(walk(a))
            return out
        if isinstance(t, sp.Mul):
            out = []
            for _ in range(len(t.args) - 1):
                out.append('*')
            for a in t.args:
                out.extend(walk(a))
            return out
        if isinstance(t, sp.Pow):
            b, ex = t.args
            if ex is sp.S.NegativeOne:
                return ['inv'] + walk(b)
            return ['pow'] + walk(b) + walk(ex)
        if type(t) in FUN:
            return [FUN[type(t)]] + walk(t.args[0])
        raise KeyError(type(t).__name__)

    try:
        return walk(e)
    except (KeyError, RecursionError):
        return None


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def _sympy_worker(tokens):
    """Returns (seconds_or_None, out_tokens_or_None, status, named_out_tokens_or_None): the
    answer twice, its constants as `<constant>` (scored) and by name (judged). The clock and
    the 1 s cap cover building the SymPy expression and ``simplify()``: SymPy already
    simplifies while it builds, and SimpliPy's clock includes reading its input. Writing the
    answer back as tokens is outside both."""
    import sympy as sp
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, SYMPY_TIMEOUT_S)
    try:
        t0 = time.perf_counter()
        try:
            e = _to_sympy(tokens)
        except _Timeout:
            raise
        except Exception:
            return (None, None, 'build_fail', None)
        s = sp.simplify(e)
        dt = time.perf_counter() - t0
    except _Timeout:
        return (None, None, 'timeout', None)
    except Exception:
        return (None, None, 'simplify_fail', None)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    out = _from_sympy(s)
    if out is None:
        return (dt, None, 'convert_fail', None)
    return (dt, out, 'ok', _from_sympy(s, names=True))


def run_sympy(corpus, tag, cores, fallback):
    """Supervised pool: RLIMIT_AS-capped workers, each pinned, hard per-row timeout backstop."""
    from concurrent.futures import TimeoutError as FutTimeout
    out = []
    t0 = time.time()
    with make_pool(SYMPY_WORKERS, SYMPY_RLIMIT_AS, cores, fallback) as pool:
        futs = [pool.schedule(_sympy_worker, args=(row,), timeout=SYMPY_BACKSTOP_S)
                for row in corpus]
        for i, fut in enumerate(futs):
            try:
                out.append(fut.result())
            except FutTimeout:
                out.append((None, None, 'timeout', None))
            except Exception:
                out.append((None, None, 'worker_lost', None))
            if (i + 1) % 8192 == 0:
                print(f'  sympy[{tag}] {i + 1}/{len(corpus)} '
                      f'({time.time() - t0:.0f}s)', flush=True)
    print(f'  sympy[{tag}] done in {time.time() - t0:.0f}s', flush=True)
    return out


# -------------------------------------------------------------------- simplipy legs
def load_engine():
    """The release's default engine, as a user loads it: installed from the hub at the pinned
    manifest revision on first use, loaded from the local copy after."""
    import logging
    from simplipy import SimpliPyEngine
    logging.getLogger('simplipy').setLevel(logging.ERROR)  # the default's announcement
    return SimpliPyEngine.load(install=True)


def run_simplipy(corpus, label, kwargs, status=False):
    """One arm: fresh engine, warm-up, per-row median of REPS calls, gc off. With ``status``, one
    untimed call per row after the timed ones reports the caps that bound it."""
    engine = load_engine()
    for row in corpus[:WARMUP_ROWS]:
        engine.simplify(row, **kwargs)
    times, firsts, outputs = [], [], []
    gc.disable()
    for row in corpus:
        ts, out = [], None
        for _ in range(REPS):
            t0 = time.perf_counter_ns()
            out = engine.simplify(row, **kwargs)
            ts.append(time.perf_counter_ns() - t0)
        times.append(float(np.median(ts)) / 1e9)
        firsts.append(ts[0] / 1e9)
        outputs.append(list(out))
    gc.enable()
    res = {'seconds': times, 'seconds_first': firsts, 'outputs': outputs}
    if status:
        caps, differ = [], 0
        for row, timed in zip(corpus, outputs):
            out, st = engine.simplify(row, return_status=True, **kwargs)
            differ += list(out) != timed
            caps.append(list(st.caps))
        res['caps'] = caps
        res['status_differs'] = differ
    print(f'  {label}: p50={np.percentile(times, 50) * 1e6:.0f}us '
          f'mean={np.mean(times) * 1e6:.0f}us', flush=True)
    return res


# ------------------------------------------------------------------------- scoring
def score(corpora, results):
    """Per-row ratio/time arrays + the per-arm summary.

    Every arm, SymPy's included, is priced in one measure, `complexity(x)` (strict's), so the
    arms' ratios share their denominator and compare row for row. Each SimpliPy arm's ratio in
    its own mode's measure, `complexity(x, mode=m)` (the measure that mode's `simplify`
    descends, where its guarantee lives), is kept beside it as `ratio_own`."""
    pricer = load_engine()
    arrays, summary = {}, {}
    for tag in CORPORA:
        corpus = corpora[tag]
        mu0 = np.array([pricer.complexity(r) for r in corpus], float)
        arrays[f'{tag}/mu0'] = mu0
        mu_in_own = {'strict': mu0}
        for label, d in results[tag]['modes'].items():
            mode = label.split('_')[0]
            ratio = np.array([pricer.complexity(r) for r in d['outputs']], float) / mu0
            if mode == 'strict':
                ratio_own = ratio
            else:
                if mode not in mu_in_own:
                    mu_in_own[mode] = np.array([pricer.complexity(r, mode=mode) for r in corpus],
                                               float)
                ratio_own = np.array([pricer.complexity(r, mode=mode) for r in d['outputs']],
                                     float) / mu_in_own[mode]
            arrays[f'{tag}/{label}/t'] = np.array(d['seconds'], float)
            arrays[f'{tag}/{label}/t_first'] = np.array(d['seconds_first'], float)
            arrays[f'{tag}/{label}/ratio'] = ratio
            arrays[f'{tag}/{label}/ratio_own'] = ratio_own
            summary[f'{tag}/{label}'] = {
                't_p50_us': float(np.percentile(d['seconds'], 50) * 1e6),
                't_first_p50_us': float(np.percentile(d['seconds_first'], 50) * 1e6),
                't_first_p95_us': float(np.percentile(d['seconds_first'], 95) * 1e6),
                't_first_max_ms': float(np.max(d['seconds_first']) * 1e3),
                'ratio_mean': float(np.mean(ratio)),
                'wins': float(np.mean(ratio < 1)),
                'inflated': int(np.sum(ratio > 1)),
                'ratio_mean_own': float(np.mean(ratio_own)),
                'wins_own': float(np.mean(ratio_own < 1)),
                'inflated_own': int(np.sum(ratio_own > 1))}
            if 'caps' in d:
                summary[f'{tag}/{label}'].update({
                    'allowance_bound': int(sum('allowance' in c for c in d['caps'])),
                    'any_cap_bound': int(sum(bool(c) for c in d['caps'])),
                    'status_call_differs': int(d['status_differs'])})
        sy_t, sy_ratio = [], []
        statuses = {}
        for (dt, toks, status, *_), m0 in zip(results[tag]['sympy'], mu0):
            statuses[status] = statuses.get(status, 0) + 1
            sy_t.append(dt if (status in ('ok', 'convert_fail') and dt is not None)
                        else np.nan)
            val = np.nan
            if status == 'ok':
                try:
                    val = float(pricer.complexity(toks)) / m0
                except Exception:
                    pass
            sy_ratio.append(val)
        arrays[f'{tag}/sympy/t'] = np.array(sy_t, float)
        arrays[f'{tag}/sympy/ratio'] = np.array(sy_ratio, float)
        r = np.array(sy_ratio, float)
        fin = r[np.isfinite(r)]
        summary[f'{tag}/sympy'] = {
            't_p50_us': float(np.nanpercentile(np.array(sy_t, float), 50) * 1e6),
            'censored': int(np.sum(~np.isfinite(r))),
            'status': statuses,
            'wins': float(np.sum(fin < 1) / len(r)),
            'inflated': int(np.sum(fin > 1))}
    return arrays, summary


# --------------------------------------------------------------------- statistics
def _boot_mean_ci(a, n_resamples=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(a)
    means = np.empty(n_resamples)
    chunk = 200
    for i in range(0, n_resamples, chunk):
        k = min(chunk, n_resamples - i)
        idx = rng.integers(0, n, size=(k, n))
        means[i:i + k] = a[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def _q(a, q, scale=1.0):
    """The q-th percentile of ``a`` (``'max'``: its maximum) times ``scale``; NaN where ``a`` is
    empty (an arm that finished no row of a corpus, or no row it shares with SymPy)."""
    if not len(a):
        return float('nan')
    return float((a.max() if q == 'max' else np.percentile(a, q)) * scale)


def compute_stats(arrays):
    """Everything the figures and the text state: per-arm stats, bootstrap CIs, the sweep."""
    out = {}
    for c in CORPORA:
        out[c] = {}
        sy_t = arrays[f'{c}/sympy/t']
        sy_fin = np.isfinite(sy_t)
        for arm in ARMS:
            r = arrays[f'{c}/{arm}/ratio']
            t = arrays[f'{c}/{arm}/t']
            cens_r = int(np.isnan(r).sum())
            cens_t = int(np.isnan(t).sum())
            r_imp = np.where(np.isnan(r), 1.0, r)  # censored -> 1.0 for stats
            t_fin = t[np.isfinite(t)]
            d = {
                'n': len(r),
                'censored_ratio': cens_r, 'censored_t': cens_t,
                'censored_ratio_share': cens_r / len(r), 'censored_t_share': cens_t / len(r),
                'ratio_mean': float(r_imp.mean()),
                'ratio_median': float(np.median(r_imp)),
                'wins': float((r_imp < 1).mean()),
                'same': float((r_imp == 1).mean()),
                'bigger': float((r_imp > 1).mean()),
                'n_wins': int((r_imp < 1).sum()),
                'n_bigger': int((r_imp > 1).sum()),
                'ratio_max': float(r_imp.max()),
                't_p50_us': _q(t_fin, 50, 1e6),
                't_p50_ms': _q(t_fin, 50, 1e3),
                't_p95_us': _q(t_fin, 95, 1e6),
                't_max_ms': _q(t_fin, 'max', 1e3),
            }
            if arm != 'sympy':
                ro = arrays[f'{c}/{arm}/ratio_own']
                d['own'] = {'ratio_mean': float(ro.mean()), 'wins': float((ro < 1).mean()),
                            'bigger': float((ro > 1).mean()), 'n_bigger': int((ro > 1).sum())}
                tf = arrays[f'{c}/{arm}/t_first']
                d['t_first_p50_us'] = float(np.median(tf) * 1e6)
                d['t_first_p95_us'] = float(np.percentile(tf, 95) * 1e6)
                d['t_first_max_ms'] = float(tf.max() * 1e3)
                sp = sy_t[sy_fin] / t[sy_fin]
                d['paired_speedup'] = {
                    'median': _q(sp, 50), 'q25': _q(sp, 25), 'q75': _q(sp, 75),
                    'max': _q(sp, 'max'), 'n_pairs': int(sy_fin.sum())}
            out[c][arm] = d
    cis = {}
    for arm in ARMS + list(SWEEP_CALLS):
        r = arrays[f'unmasked/{arm}/ratio']
        r = np.where(np.isnan(r), 1.0, r)
        lo, hi = _boot_mean_ci(r)
        cis[f'unmasked/{arm}'] = [float(lo), float(hi)]
    out['boot_ci_mean_ratio'] = cis
    sweep = {}
    for arm in SWEEP_ORDER:
        r = arrays[f'unmasked/{arm}/ratio']
        t = arrays[f'unmasked/{arm}/t']
        lo, hi = cis[f'unmasked/{arm}']
        ro = arrays[f'unmasked/{arm}/ratio_own']
        sweep[arm] = {'mean': float(r.mean()), 'ci_lo': lo, 'ci_hi': hi,
                      'wins': float((r < 1).mean()),
                      'same': float((r == 1).mean()),
                      'bigger': float((r > 1).mean()),
                      'mean_own': float(ro.mean()), 'wins_own': float((ro < 1).mean()),
                      't_p50_us': float(np.median(t) * 1e6)}
    for mode, base in (('strict', 'strict_e0'), ('permissive', 'permissive_e0')):
        sweep[f'{mode}_time_vs_e0'] = sweep[mode]['t_p50_us'] / sweep[base]['t_p50_us'] - 1
    out['sweep'] = sweep
    out['totals'] = {arm: {
        'n_sr': sum(out[c][arm]['n'] for c in ('unmasked', 'masked')),
        'n_bigger_sr': sum(out[c][arm]['n_bigger'] for c in ('unmasked', 'masked'))}
        for arm in ARMS}
    for arm in ENGINE_ARMS:
        out['totals'][arm]['n_bigger_sr_own'] = sum(out[c][arm]['own']['n_bigger']
                                                    for c in ('unmasked', 'masked'))
    return out


# ---------------------------------------------------------------------- figures
BG = '#fbfbf9'
INK = '#1a1a1a'
SUB = '#5a5a5a'
FOOT = '#666666'
GRID = '#e3e3df'
SPINE = '#c9c9c4'
ANNOT = '#444444'

C = {'strict': '#1f77b4', 'permissive': '#2ca02c', 'sympy': '#d62728'}
LBL = {'strict': 'SimpliPy strict (default)', 'permissive': 'SimpliPy permissive',
       'sympy': 'SymPy simplify'}
ARMS = ['strict', 'permissive', 'sympy']
ENGINE_ARMS = ['strict', 'permissive']
SWEEP_ORDER = ('strict_e0', 'strict_e4', 'strict', 'permissive_e0', 'permissive')

DPI = 170

TIME_TICKS = ([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10],
              ['1 us', '10 us', '100 us', '1 ms', '10 ms', '100 ms',
               '1 s', '10 s'])
SPEED_TICKS = ([1, 10, 100, 1e3, 1e4, 1e5, 1e6],
               ['1x', '10x', '100x', '1,000x', '10,000x', '100,000x',
                '1,000,000x'])

ENGINE_NOTE = 'engine acj-4-llm_0.16, default call'
CORPUS_META = {
    'unmasked': dict(
        head='Benchmark — SR prior, unmasked',
        meta=f'Benchmark — unmasked leg  ·  {ENGINE_NOTE}  ·  SymPy 1.14.0 (1 s cap)  ·  '
             'corpus: SR prior v25, seed 20260830  ·  scored by the shipped complexity(), '
             'one measure for every arm',
        out='ecdf_unmasked.png'),
    'masked': dict(
        head='Benchmark — SR prior, masked',
        meta=f'Benchmark — masked leg  ·  {ENGINE_NOTE}  ·  SymPy 1.14.0 (1 s cap)  ·  '
             "corpus: v25 prior, seed 20260830, mask policy 'all'  ·  scored by the shipped "
             'complexity(), one measure for every arm',
        out='ecdf_masked_raw.png'),
    'external': dict(
        head='Benchmark — external: SOOSE',
        meta=f'Benchmark — external leg  ·  {ENGINE_NOTE}  ·  SymPy 1.14.0 (1 s cap)  ·  '
             'corpus: SOOSE fc/nc/wc, all rows compile  ·  scored by the shipped '
             'complexity(), one measure for every arm',
        out='ecdf_external.png'),
}

PANEL_X = [0.040, 0.373, 0.706]
PANEL_W = 0.270
RATIO_LABEL = 'size ratio   (output complexity / input complexity)'


def f_us(v):
    return f'{v:,.0f}us'


def f_ms(v):
    return f'{v:,.1f}ms'


def f_pct1(f):
    return f'{f * 100:.1f}%'


def f_big(frac):
    p = frac * 100
    if p == 0.0:
        return '0.0%'
    if p >= 0.1:
        return f'{p:.1f}%'
    if p >= 0.01:
        return f'{p:.2f}%'
    return f'{p:.3f}%'


def f_x(v):
    return f'{v:,.0f}x'


def f_max(v):
    return '1' if v == 1.0 else f'{v:.3f}'


def ecdf(vals, n):
    v = np.sort(np.asarray(vals)[np.isfinite(vals)])
    return v, np.arange(1, len(v) + 1) / n


def style_ax(ax, fs=10):
    ax.set_facecolor(BG)
    ax.grid(True, which='major', color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=INK, labelsize=fs, direction='out')
    ax.tick_params(which='minor', colors=SPINE)


def panel_title(fig, x, y, title, subtitle, fs=13, sfs=10.5, dy=0.017):
    fig.text(x, y, title, fontweight='bold', fontsize=fs, color=INK)
    fig.text(x, y - dy, subtitle, fontsize=sfs, color=SUB)


def table(fig, label_x, y0, dy, cols, rows, fs=9.5, sw=0.011, sh=0.014,
          label_pad=0.016):
    """cols: [(header, x_right)]; rows: [(label, color_or_None, [cells])]."""
    from matplotlib.patches import Rectangle
    for h, xr in cols:
        fig.text(xr, y0, h, ha='right', va='center', color=SUB,
                 fontsize=fs, family='monospace')
    for i, (label, color, cells) in enumerate(rows):
        y = y0 - dy * (i + 1)
        if color is not None:
            fig.patches.append(Rectangle(
                (label_x, y - sh / 2), sw, sh, transform=fig.transFigure,
                facecolor=color, edgecolor='none', clip_on=False))
        fig.text(label_x + label_pad, y, label, va='center',
                 fontsize=fs + 0.5, color=INK)
        for (h, xr), cell in zip(cols, cells):
            fig.text(xr, y, cell, ha='right', va='center', fontsize=fs,
                     color=INK, family='monospace')


def footnote(fig, x, y, s, fs=8.7):
    fig.text(x, y, s, fontsize=fs, color=FOOT, style='italic')


def ratio_panel(ax, A, S, corpus, arms, lw=2.4, arrow=True):
    n = S[corpus]['strict']['n']
    for a in arms:
        r = A[f'{corpus}/{a}/ratio']
        x, y = ecdf(r, n)
        ax.plot(x, y, color=C[a], lw=lw, solid_capstyle='butt', zorder=3)
        ax.scatter([1.0], [S[corpus][a]['wins']], s=26, color=C[a], zorder=6)
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(0, 2.01, 0.25))
    ax.set_xticklabels([f'{v:.2f}' for v in np.arange(0, 2.01, 0.25)])
    ax.axvline(1.0, color=ANNOT, ls=(0, (4, 3)), lw=1.2, zorder=2)
    ax.text(1.035, 0.56, 'ratio 1.0 = no change in size', fontsize=9, color=ANNOT,
            bbox=dict(fc=BG, ec='none', pad=1))
    if arrow:
        ax.annotate('', xy=(0.08, 0.40), xytext=(0.60, 0.40),
                    arrowprops=dict(arrowstyle='->', color=SUB, lw=1.2))
        ax.text(0.34, 0.445, 'compresses more', fontsize=9.5, color=SUB,
                ha='center')
    ax.set_xlabel(RATIO_LABEL, fontsize=11, color=INK)
    ax.set_ylabel('fraction of rows', fontsize=11, color=INK)


def time_panel(ax, A, S, corpus, arms, lw=2.4, cap_note=None):
    n = S[corpus]['strict']['n']
    for a in arms:
        t = A[f'{corpus}/{a}/t']
        x, y = ecdf(t, n)
        ax.plot(x, y, color=C[a], lw=lw, solid_capstyle='butt', zorder=3)
    ax.set_xscale('log')
    ax.set_xlim(1e-6, 10)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(TIME_TICKS[0])
    ax.set_xticklabels(TIME_TICKS[1])
    ax.axvline(1.0, color=ANNOT, ls=(0, (4, 3)), lw=1.4, zorder=2)
    ax.text(0.78, 0.30, '1 s cap', fontsize=9, color=ANNOT, rotation=90,
            ha='right', va='bottom')
    if cap_note:
        ax.text(1.15, 0.45, cap_note, fontsize=9, color=ANNOT, va='center')
    ax.set_xlabel('wall clock per row  (log scale)', fontsize=11, color=INK)
    ax.set_ylabel('fraction of rows', fontsize=11, color=INK)


def speed_panel(ax, A, S, corpus, lw=2.4):
    sy_t = A[f'{corpus}/sympy/t']
    fin = np.isfinite(sy_t)
    n_pairs = int(fin.sum())
    for a in ENGINE_ARMS:
        sp = sy_t[fin] / A[f'{corpus}/{a}/t'][fin]
        x, y = ecdf(sp, n_pairs)
        ax.plot(x, y, color=C[a], lw=lw, solid_capstyle='butt', zorder=3)
    ax.set_xscale('log')
    ax.set_xlim(0.5, 1.2e6)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(SPEED_TICKS[0])
    ax.set_xticklabels(SPEED_TICKS[1])
    ax.axvline(1.0, color=ANNOT, ls=(0, (4, 3)), lw=1.4, zorder=2)
    ax.text(1.25, 0.05, 'parity with SymPy', fontsize=9, color=ANNOT)
    med = S[corpus]['strict']['paired_speedup']['median']
    ax.axvline(med, color=C['strict'], ls=(0, (1, 2)), lw=1.6, zorder=2)
    ax.text(med * 0.8, 0.95, f'median {med:,.0f}x', fontsize=9.5,
            color=C['strict'], ha='right', zorder=7)
    ax.set_xlabel('SymPy time / SimpliPy time, same row  (log scale)',
                  fontsize=11, color=INK)
    ax.set_ylabel('fraction of rows', fontsize=11, color=INK)


def make_readme(plt, A, S, figdir):
    n = S['unmasked']['strict']['n']
    fig = plt.figure(figsize=(12.4, 5.4), dpi=DPI, facecolor=BG)

    # left: ratio ECDF
    axl = fig.add_axes([0.055, 0.415, 0.42, 0.445])
    style_ax(axl, fs=10.5)
    ratio_panel(axl, A, S, 'unmasked', ARMS, lw=3.0)
    panel_title(fig, 0.055, 0.945, 'Expression size after simplification',
                'output / input complexity, paired per row;  SR prior, '
                f'unmasked (n={n:,})', fs=14.5, sfs=11, dy=0.037)

    ci = S['boot_ci_mean_ratio']
    rows = []
    for a in ARMS:
        d = S['unmasked'][a]
        lo, hi = ci[f'unmasked/{a}']
        rows.append((LBL[a], C[a], [
            f"{d['ratio_mean']:.3f} [{lo:.3f}, {hi:.3f}]",
            f_pct1(d['wins']), f_pct1(d['same']), f_big(d['bigger'])]))
    table(fig, 0.055, 0.315, 0.052,
          [('mean [95% CI]', 0.345), ('smaller', 0.40), ('equal', 0.443),
           ('bigger', 0.497)], rows, fs=9.2, sw=0.010, sh=0.022)
    cens_pct = S['unmasked']['sympy']['censored_ratio'] / n * 100
    footnote(fig, 0.055, 0.055,
             "'smaller'/'equal'/'bigger' = ratio <1/=1/>1;  SymPy censored "
             f'rows ({cens_pct:.1f}%: timeout/unpriceable)', fs=8.3)
    footnote(fig, 0.055, 0.022,
             'score ratio 1 and end the curve below 1;  engine acj-4-llm_0.16 '
             '(default call), SymPy 1.14.0', fs=8.3)

    # right: wall clock ECDF
    axr = fig.add_axes([0.575, 0.415, 0.40, 0.445])
    style_ax(axr, fs=10.5)
    time_panel(axr, A, S, 'unmasked', ARMS, lw=3.0)
    panel_title(fig, 0.575, 0.945, 'Wall clock: time to simplify one row',
                'each row timed alone on a pinned core;  SymPy capped at 1 s',
                fs=14.5, sfs=11, dy=0.037)

    rows = []
    for a in ARMS:
        d = S['unmasked'][a]
        rows.append((LBL[a], C[a],
                     [f_us(d['t_p50_us']), f_us(d['t_p95_us'])]))
    table(fig, 0.575, 0.315, 0.052,
          [('median', 0.83), ('p95', 0.94)], rows, fs=9.5, sw=0.010,
          sh=0.022)
    med = S['unmasked']['strict']['paired_speedup']['median']
    n_pairs = S['unmasked']['strict']['paired_speedup']['n_pairs']
    cap_pct = S['unmasked']['sympy']['censored_t'] / n * 100
    footnote(fig, 0.575, 0.055,
             f'median paired speedup {med:,.0f}x (SymPy/strict, rows where '
             f'SymPy finished: {n_pairs:,})', fs=8.3)
    footnote(fig, 0.575, 0.022,
             f'{cap_pct:.1f}% of rows hit the cap (censored): curve ends '
             'below 1; SymPy stats are lower bounds', fs=8.3)

    path = os.path.join(figdir, 'ecdf_readme.png')
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return path


def make_corpus(plt, A, S, corpus, figdir):
    meta = CORPUS_META[corpus]
    d = S[corpus]
    n = d['strict']['n']
    cens_r, cens_t = d['sympy']['censored_ratio'], d['sympy']['censored_t']
    n_pairs = d['strict']['paired_speedup']['n_pairs']

    fig = plt.figure(figsize=(19.5, 6.5), dpi=DPI, facecolor=BG)
    fig.text(0.008, 0.952, f"{meta['head']} (n={n:,})", fontweight='bold',
             fontsize=15.5, color=INK)
    fig.text(0.008, 0.912, meta['meta'], fontsize=9, color=SUB)

    def col_ax(x0):
        ax = fig.add_axes([x0, 0.40, PANEL_W, 0.40])
        style_ax(ax)
        return ax

    def foot(x0, lines):
        for i, text in enumerate(lines):
            footnote(fig, x0, 0.104 - 0.027 * i, text, fs=8.4)

    # --- left: headline size ECDF
    x0 = PANEL_X[0]
    panel_title(fig, x0, 0.858, 'Headline: expression size',
                'every arm priced by one complexity()', fs=12, sfs=10,
                dy=0.030)
    ratio_panel(col_ax(x0), A, S, corpus, ARMS)
    rows = []
    for a in ARMS:
        s = d[a]
        rows.append((LBL[a], C[a], [
            f"{s['ratio_median']:.3f}", f_pct1(s['wins']), f_pct1(s['same']),
            f_big(s['bigger']), f_max(s['ratio_max'])]))
    table(fig, x0, 0.300, 0.040,
          [('median', x0 + 0.125), ('wins', x0 + 0.158),
           ('equal', x0 + 0.191), ('bigger', x0 + 0.228),
           ('max', x0 + 0.268)], rows, sw=0.006, sh=0.021, label_pad=0.011)
    foot(x0, [
        "'wins'/'equal'/'bigger' = ratio <1/=1/>1, summing to 100%;",
        "'max' is the true max (axis clipped at 2.0)",
        f'SymPy censored rows — {cens_r:,} of {n:,} '
        f'({cens_r / n * 100:.1f}%) — score ratio 1.0 in the stats',
        'and end the curve below 1'])

    # --- middle: wall clock
    x0 = PANEL_X[1]
    panel_title(fig, x0, 0.858, 'Wall clock: time to simplify one row',
                'each row timed alone on a pinned core;  SymPy 1.14.0 under a '
                '1 s cap', fs=12, sfs=10, dy=0.030)
    time_panel(col_ax(x0), A, S, corpus, ARMS,
               cap_note=f'{cens_t / n * 100:.1f}% of rows stop\nat the '
                        'cap; curve\nends below 1')
    rows = []
    for a in ARMS:
        s = d[a]
        cens = f'{s["censored_t"] / n * 100:.1f}%'
        rows.append((LBL[a], C[a], [
            f_us(s['t_p50_us']), f_us(s['t_p95_us']), f_ms(s['t_max_ms']),
            cens]))
    table(fig, x0, 0.300, 0.040,
          [('median', x0 + 0.131), ('p95', x0 + 0.178),
           ('max', x0 + 0.225), ('censored', x0 + 0.269)], rows,
          sw=0.006, sh=0.021, label_pad=0.011)
    foot(x0, [
        'SymPy stats cover finished rows; censored rows are ≥ 1 s:',
        'true median/p95/max are larger'])

    # --- right: paired speedup
    x0 = PANEL_X[2]
    panel_title(fig, x0, 0.858,
                'Paired speedup: how much faster on the SAME expression',
                f'over the {n_pairs:,} rows where SymPy finished; censored '
                'rows could only raise it', fs=12, sfs=10, dy=0.030)
    speed_panel(col_ax(x0), A, S, corpus)
    rows = []
    for a in ENGINE_ARMS:
        p = d[a]['paired_speedup']
        rows.append((f'SymPy / {a}', C[a], [
            f_x(p['median']), f_x(p['q25']), f_x(p['q75']), f_x(p['max'])]))
    table(fig, x0, 0.300, 0.040,
          [('median', x0 + 0.125), ('q25', x0 + 0.161),
           ('q75', x0 + 0.201), ('max', x0 + 0.268)], rows,
          sw=0.006, sh=0.021, label_pad=0.011)
    foot(x0, [
        'medians over rows where SymPy finished; censored rows are',
        "sympy's slowest, so every number here is an underestimate"])

    path = os.path.join(figdir, meta['out'])
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return path


def make_sweep(plt, A, S, figdir):
    n = S['unmasked']['strict']['n']
    fig = plt.figure(figsize=(8.6, 5.9), dpi=DPI, facecolor=BG)
    panel_title(fig, 0.085, 0.945,
                'Search budget: expression size by effort',
                f'unmasked SR leg, {n:,} rows; every arm priced by one '
                'complexity()', fs=13.5, sfs=10.5, dy=0.045)
    ax = fig.add_axes([0.085, 0.43, 0.885, 0.415])
    style_ax(ax, fs=10)
    CE = {'strict_e0': '#9ab8d6', 'strict_e4': '#e0a010', 'strict': '#1f77b4',
          'permissive_e0': '#a9d3a0', 'permissive': '#2ca02c'}
    LS = {'strict_e0': (0, (5, 3)), 'strict_e4': (0, (1, 1.5)), 'strict': '-',
          'permissive_e0': (0, (5, 3)), 'permissive': '-'}
    for z, a in enumerate(SWEEP_ORDER):
        x, y = ecdf(A[f'unmasked/{a}/ratio'], n)
        ax.plot(x, y, color=CE[a], lw=2.4, ls=LS[a], zorder=3 + z)
        ax.scatter([1.0], [S['sweep'][a]['wins']], s=18, color=CE[a], zorder=9)
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(0, 2.01, 0.25))
    ax.set_xticklabels([f'{v:.2f}' for v in np.arange(0, 2.01, 0.25)])
    ax.axvline(1.0, color=ANNOT, ls=(0, (4, 3)), lw=1.2, zorder=2)
    ax.text(1.035, 0.50, 'ratio 1.0 = no change in size', fontsize=9, color=ANNOT,
            bbox=dict(fc=BG, ec='none', pad=1))
    ax.set_xlabel(RATIO_LABEL, fontsize=11, color=INK)
    ax.set_ylabel('fraction of rows', fontsize=11, color=INK)

    rows = []
    for a, lbl in (('strict_e0', 'strict, effort=0 (no search)'),
                   ('strict_e4', 'strict, effort=4 (default before 0.15)'),
                   ('strict', 'strict, default call'),
                   ('permissive_e0', 'permissive, effort=0 (no search)'),
                   ('permissive', 'permissive, default call')):
        s = S['sweep'][a]
        rows.append((lbl, CE[a], [
            f"{s['mean']:.4f} [{s['ci_lo']:.4f}, {s['ci_hi']:.4f}]",
            f_pct1(s['wins']), f_pct1(s['same']), f_big(s['bigger']),
            f_us(s['t_p50_us'])]))
    table(fig, 0.085, 0.315, 0.046,
          [('mean [95% CI]', 0.62), ('smaller', 0.705), ('equal', 0.78),
           ('bigger', 0.855), ('median t', 0.965)], rows, fs=8.8, sw=0.012,
          sh=0.020, label_pad=0.020)
    footnote(fig, 0.085, 0.030,
             'engine acj-4-llm_0.16, unmasked SR leg (v25 prior, seed '
             '20260830); the same protocol and rows as the other panels')
    path = os.path.join(figdir, 'ecdf_effort_sweep.png')
    fig.savefig(path, dpi=DPI, facecolor=BG)
    plt.close(fig)
    return path


def make_figures(arrays, stats, figdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    paths = [make_readme(plt, arrays, stats, figdir)]
    for corpus in CORPORA:
        paths.append(make_corpus(plt, arrays, stats, corpus, figdir))
    paths.append(make_sweep(plt, arrays, stats, figdir))
    return paths


# --------------------------------------------------------------------- judge leg
def _bridged(tokens):
    """The input as handed to SymPy, in the engine's language: every ``rootn A n`` as the power
    SymPy receives (``_to_sympy``), ``pow A 1/n`` for an integer literal n (``pow A neg 1/|n|``
    below zero), ``pow A inv B`` for any other index B. ValueError where the tokens are no one
    expression."""
    pos = 0

    def rec():
        nonlocal pos
        t = tokens[pos]
        pos += 1
        kids = [rec() for _ in range(ARITY.get(t, 0))]
        if t != 'rootn':
            return [t] + [tok for kid in kids for tok in kid]
        a, b = kids
        try:
            n = int(b[0]) if len(b) == 1 else None
        except ValueError:
            n = None
        if n:
            inv = ['1'] if abs(n) == 1 else [f'1/{abs(n)}']
            return ['pow'] + a + (inv if n > 0 else ['neg'] + inv)
        return ['pow'] + a + ['inv'] + b

    try:
        out = rec()
    except IndexError:
        raise ValueError('no one expression') from None
    if pos != len(tokens):
        raise ValueError('trailing tokens')
    return out


def sympy_judged_pair(inp, out):
    """The rewrite SymPy made, as it is judged: the input as handed to SymPy -> SymPy's answer,
    both with SymPy's constants as `<constant>` leaves (the rule reading, as SimpliPy's answers:
    a constant of the input takes any value, one of the answer is fitted to it). Where the input
    holds a root SymPy reads as another power (``_root_bridge``), the input is ``_bridged``.
    -> (lhs, rhs, bridged): bridged True (the bridged input), False (no such root), None (the
    bridge failed: the input as it stands, the row out of the headline)."""
    if not _root_bridge(inp):
        return list(inp), list(out), False
    try:
        return _bridged(list(inp)), list(out), True
    except ValueError:
        return list(inp), list(out), None


#: The judgment's lanes of points a refusal was read at: float64's refusals (its agreement within 8
#: units in the last place, then strict's kind reading), then the reals' counterexamples and
#: permissive's own.
WITNESS_LANES = ('unrealised', 'kind_refused', 'points', 'permissive_points')
#: What a point shows, by the judge's own float64 agreement (within 8 units in the last place, the
#: two zeros one value: ``compare_deployed_realised``) of the two sides' doubles. Only where the
#: input evaluates in float64 in range (no operation overflows or underflows: ``d_eval``'s range
#: flag) to a finite value: 'class' (the answer infinite or undefined), 'value' (the answer finite,
#: apart beyond that agreement, at a point where the reals refute the rewrite: a counterexample of
#: the reals' KILL), 'value-f64' (the answer finite, apart beyond that agreement, at a point of
#: float64's lanes alone, where the reals do not refute it). The points 0.15's semantics leave to
#: the answer are excluded, by kind: 'input-out-of-range' (an operation of the input leaves
#: float64's range: the agreement does not apply), 'input-undefined' (the input is NaN: the answer
#: may take any value), 'input-infinite' (the input is infinite). 'agree': the agreement holds at
#: the point. The headline counts the refusals with a 'class' or 'value' point.
CHANGES = ('class', 'value', 'value-f64', 'input-infinite', 'input-out-of-range',
           'input-undefined', 'agree')
HEADLINE_CHANGES = ('class', 'value')
EXCLUDED_CHANGES = ('input-infinite', 'input-out-of-range', 'input-undefined')
REALS_LANES = ('points', 'permissive_points')


def _witnesses(detail, lhs, rhs, limit=2):
    """The points the judge read in refusing the rewrite, each with both sides evaluated in
    float64 by SimpliPy's evaluator (``_contract.d_eval``, the core's own kernels) and read by the
    judge's float64 agreement (``CHANGES``). -> ``(witnesses, change)``: up to ``limit`` points,
    value-changing ones first, the strongest change any point shows (None: no point
    evaluated), and every change a point shows. Each side is read with the judge's own names for
    a rule's constants (``<C_L0>``, ... on the input, ``<C_R0>``, ... fitted on the answer)."""
    import math

    from simplipy.verify import _contract
    rows, seen = [], set()
    try:
        tl = _contract.parse(list(lhs), '<C_L>', number=True)
        tr = _contract.parse(list(rhs), '<C_R>', number=True)
    except Exception:
        return [], None, []

    def points(lanes):
        for lane in lanes:
            for item in detail.get(lane) or ():
                env = item[1] if isinstance(item, tuple) else item
                if not isinstance(env, dict):
                    continue
                try:
                    point = {str(k): float(v) for k, v in env.items()}
                except (TypeError, ValueError):
                    continue
                yield lane, item, point, tuple(sorted(point.items()))

    # the reals' counterexamples, wherever a lane lists them
    refuted = {key for _, _, _, key in points(REALS_LANES)} \
        if detail.get('verdict') == 'KILL' else set()
    for lane, item, point, key in points(WITNESS_LANES):
        if key in seen:
            continue
        seen.add(key)
        try:
            in_range = [True]
            with np.errstate(all='ignore'):
                a = float(_contract.d_eval(tl, point, in_range))
                b = float(_contract.d_eval(tr, point))
            agree = _contract.compare_deployed_realised(_contract.cls_np(a), _contract.cls_np(b))
        except Exception:
            continue
        if agree == 'eq':
            change = 'agree'
        elif not in_range[0]:
            change = 'input-out-of-range'
        elif math.isnan(a):
            change = 'input-undefined'
        elif math.isinf(a):
            change = 'input-infinite'
        elif not math.isfinite(b):
            change = 'class'
        else:
            change = 'value' if key in refuted else 'value-f64'
        rows.append({'point': point, 'input': a, 'answer': b, 'input_in_range': in_range[0],
                     'f6': agree, 'change': change, 'lane': lane,
                     'kind': item[0] if isinstance(item, tuple) else None})
    if not rows:
        return [], None, []
    rows.sort(key=lambda r: CHANGES.index(r['change']))
    return rows[:limit], rows[0]['change'], sorted({r['change'] for r in rows}, key=CHANGES.index)


#: The monitor's verdicts as readings: allowed, refused, no answer.
READING = {'OK': True, 'VIOLATION': False, 'UNSCORED': None}


def _judge_worker(lhs, rhs):
    """One rewrite, judged once and read as a whole answer in each mode: True allowed, False
    refused, None no answer, with the judge's reason and, where a mode refuses, float64
    witnesses. These are the steps of the monitor's ``judge_pair(lhs, rhs, mode=m)`` with no
    engine (the rewrite read as a rule, the rule judge's judgment with the input's limit not
    read, ``_whole_answer``'s reading in mode m), run once for both modes instead of once per
    mode; the gate checks every verdict against ``judge_pair`` itself."""
    from simplipy.verify import _contract
    from simplipy.verify._monitor import _as_rule, _whole_answer
    out = {}
    t0 = time.perf_counter()
    try:
        rule_lhs, rule_rhs = _as_rule(list(lhs), list(rhs), None)
        with _contract.limits_off():
            detail = _contract.judge_rule(rule_lhs, rule_rhs)
    except Exception as error:       # judge_pair: an unreadable rewrite is UNSCORED
        for mode in JUDGE_MODES:
            out[mode], out[f'{mode}_why'] = None, f'{type(error).__name__}: {error}'[:240]
        out['seconds'] = time.perf_counter() - t0
        return out
    # the judge's own names for what it found, as it gives them
    out['reals_verdict'] = detail.get('verdict')
    out['tier'] = detail.get('tier')
    out['reals_kinds'] = sorted(detail.get('kinds') or ())
    out['f64_kinds'] = sorted(detail.get('f64_kinds') or ())
    out['basis'] = detail.get('basis')
    for mode in JUDGE_MODES:
        verdict, why = _whole_answer(rule_lhs, rule_rhs, detail, mode, None, True)
        out[mode] = READING[verdict]
        out[f'{mode}_why'] = str(why)[:240]
    out['seconds'] = time.perf_counter() - t0
    if False in (out[m] for m in JUDGE_MODES):
        out['witness'], out['change'], out['changes_seen'] = _witnesses(detail, rule_lhs,
                                                                        rule_rhs)
    return out


def run_judgments(pairs, cores, fallback, ckpt, label='', timeout=JUDGE_TIMEOUT_S):
    """Judge each unique pair in a pinned, RLIMIT_AS-capped pool, ``timeout`` seconds per pair;
    checkpoint to ``ckpt`` and resume from it. -> {pair: result}."""
    from concurrent.futures import TimeoutError as FutTimeout
    done = {}
    if ckpt and os.path.exists(ckpt):
        with open(ckpt, 'rb') as fh:
            done = pickle.load(fh)
    todo = [p for p in dict.fromkeys(pairs) if p not in done]
    print(f'  judge{label}: {len(todo)} pairs to judge ({len(done)} resumed)', flush=True)
    if not todo:
        return done
    t0 = shown = time.time()
    with make_pool(JUDGE_WORKERS, JUDGE_RLIMIT_AS, cores, fallback) as pool:
        futs = [(p, pool.schedule(_judge_worker, args=p, timeout=timeout)) for p in todo]
        for i, (p, fut) in enumerate(futs):
            try:
                done[p] = dict(fut.result(), status='ok')
            except FutTimeout:
                done[p] = {'status': 'timeout'}
            except Exception as error:
                done[p] = {'status': f'error: {type(error).__name__}: {str(error)[:200]}'}
            if ckpt and ((i + 1) % 2000 == 0 or i + 1 == len(futs)):
                with open(ckpt + '.tmp', 'wb') as fh:
                    pickle.dump(done, fh)
                os.replace(ckpt + '.tmp', ckpt)
            if (i + 1) % 2000 == 0 or time.time() - shown > 300:
                shown = time.time()
                print(f'  judge{label} {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)',
                      flush=True)
    print(f'  judge{label}: done in {time.time() - t0:.0f}s', flush=True)
    return done


def _undecided_verdicts():
    """The reals' verdicts that are no decision, as the monitor names them
    (``_monitor._REALS_UNDECIDED``: NO-WITNESS, UNRESOLVED-COVERAGE, UNSUPPORTED-SHAPE,
    JUDGE-TIMEOUT, UNDECIDED-MEASURE)."""
    from simplipy.verify._monitor import _REALS_UNDECIDED
    return tuple(_REALS_UNDECIDED)


def _verdict(res, mode):
    """allowed, refused or undecided. Undecided: no judgment (a timeout, an error), no answer in
    the mode (the monitor's UNSCORED), and a refusal the mode gives where the reals' verdict is no
    decision (``_undecided_verdicts``: the monitor refuses it as it stands, fail closed)."""
    if res.get('status') != 'ok' or res[mode] is None:
        return 'undecided'
    if res[mode] is False and res.get('reals_verdict') in _undecided_verdicts():
        return 'undecided'
    return 'allowed' if res[mode] else 'refused'


def _undecided_reason(res, mode):
    """Why a rewrite is undecided in ``mode``, in the judge's names."""
    if res.get('status') == 'timeout':
        return 'timeout'
    if res.get('status') != 'ok':
        return 'error'
    if res[mode] is None:
        return f"no answer ({res.get('reals_verdict') or 'unreadable'})"
    return f"refused fail-closed ({res.get('reals_verdict')})"


def run_gate(cores, fallback):
    """The gate, through the judged pipeline (the SymPy pair mapping, the pool, the reading)."""
    pairs, rows = [], []
    for name, inp, ans, expect in JUDGE_GATE:
        lhs, rhs, _ = sympy_judged_pair(inp.split(), ans.split())
        pairs.append((tuple(lhs), tuple(rhs)))
        rows.append((name, lhs, rhs, expect))
    got = run_judgments(pairs, cores, fallback, None, label='[gate]')
    from simplipy.verify._monitor import judge_pair
    report, passed = [], True
    for (name, lhs, rhs, expect), p in zip(rows, pairs):
        verdicts = {m: _verdict(got[p], m) for m in JUDGE_MODES}
        # the worker's reading must be the entry point's own (the monitor's OK / VIOLATION /
        # UNSCORED, before undecided reals are read as undecided)
        entry = {m: judge_pair(lhs, rhs, mode=m)[0] for m in JUDGE_MODES}
        raw = {m: {True: 'OK', False: 'VIOLATION', None: 'UNSCORED'}[got[p].get(m)]
               if got[p].get('status') == 'ok' else got[p].get('status') for m in JUDGE_MODES}
        ok = all(verdicts[m] == want for m, want in expect.items()) and raw == entry
        passed &= ok
        report.append({'rewrite': name, 'judged': [' '.join(lhs), ' '.join(rhs)],
                       'expect': expect, 'got': verdicts, 'judge_pair': entry, 'ok': ok})
        print(f'  gate {"ok  " if ok else "FAIL"} {name}: {verdicts} (expected {expect}; '
              f'judge_pair {entry})', flush=True)
    return passed, report


def _root_bridge(tokens):
    """Does the input hold a root the SymPy bridge hands SymPy as a power ``x**(1/n)`` whose
    reading differs from the engine's real root: an odd integer index (SymPy's principal branch
    against the real root at x < 0), or an index that is no integer literal (a constant, a
    decimal, an expression: the power against the engine's root)?"""
    for i, t in enumerate(tokens[:-1]):
        if t != 'rootn':
            continue
        need, j = 1, i + 1  # the index is the second operand: skip the first
        while need and j < len(tokens):
            need += ARITY.get(tokens[j], 0) - 1
            j += 1
        if j >= len(tokens):
            continue
        try:
            if int(tokens[j]) % 2 == 1:
                return True
        except ValueError:
            return True
    return False


def _new_counts(sympy):
    c = {'rows': 0, 'censored': 0, 'unchanged': 0, 'judged': 0, 'allowed': 0, 'refused': 0,
         'undecided': 0,
         'undecided_no_answer': 0, 'undecided_timeout': 0, 'undecided_error': 0,
         'undecided_fail_closed': 0, 'undecided_by_reason': {},
         # the refusals with at least one point of each change (``CHANGES``), excluded ones too
         'refused_with_point': {k: 0 for k in CHANGES},
         # the refusals by what the judge's points show in float64 (CHANGES; 'none': the
         # judgment names no point both sides evaluate at), and by the judge's own names
         'refused_change': {k: 0 for k in CHANGES + ('none',)}, 'refused_by_kind': {},
         'refused_new_number': 0, 'refused_new_number_value_change': 0,
         # refusals whose answer has a computed number ``_restored`` restores, and those of them
         # the restored answer is allowed (the number's spelling alone refused)
         'refused_restorable': 0, 'refused_fold_only': 0, 'refused_value_change_fold_only': 0}
    if sympy:
        # from_bridge: rows judged from the input as handed to SymPy (``sympy_judged_pair``),
        # their refusals and those in the headline; bridge_failed: rows the bridge could not
        # write, judged from the input as it stands and kept out of the headline
        c.update({'censored_by_status': {}, 'from_bridge': 0, 'refused_from_bridge': 0,
                  'refused_value_change_from_bridge': 0, 'bridge_failed': 0,
                  'refused_bridge_failed': 0, 'wins_judged': 0, 'wins_refused': 0})
    return c


def _kind_key(res):
    """A refusal's kind as the judge names it: the reals' verdict and tier, the reals' kinds and
    float64's kinds, read off the judgment."""
    return (f"{res.get('reals_verdict')} ({res.get('tier')}); reals "
            f"{'+'.join(res.get('reals_kinds') or ()) or '-'}; float64 "
            f"{'+'.join(res.get('f64_kinds') or ()) or '-'}")


def _numbers(tokens):
    """The magnitudes of the numbers a side spells (as the judge reads a literal)."""
    from simplipy.verify import _contract
    out = set()
    for t in tokens:
        try:
            v = _contract.literal_value(t)
        except Exception:
            continue
        if v is not None:
            out.add(abs(v))
    return out


def _new_number(pair):
    """Does the answer spell a number the input does not (up to its sign): a number its
    simplifier computed (a fold), which the judge reads as the exact value of its double?"""
    return bool(_numbers(pair[1]) - _numbers(pair[0]))


def _f64(tokens):
    """float64's value of a number-only expression by SimpliPy's evaluator, else None."""
    from simplipy.verify import _contract
    try:
        with np.errstate(all='ignore'):
            v = float(_contract.d_eval(_contract.parse(list(tokens)), {}))
    except Exception:
        return None
    return v if np.isfinite(v) else None


def _restored(pair):
    """THE ANSWER WITH ITS COMPUTED NUMBERS RESTORED: each number the answer spells and the input
    does not (``_new_number``) whose float64 value is, up to its sign, the float64 value of a
    part of the input made of numbers alone (both by SimpliPy's evaluator, equal as doubles) is
    written as that part (the shortest such part). The judge reads a written number as the exact
    value of its double; a refusal the restored answer does not get is a refusal of the number's
    spelling alone: the fold (``0.1*3`` written as ``0.30000000000000004``), or a literal of the
    input written as its double's shortest spelling. -> the restored pair, or None where no
    number is restored."""
    from simplipy.verify import _contract
    lhs, rhs = pair
    try:
        tree = _contract._term(list(lhs))
    except (ValueError, IndexError):
        return None
    parts = {}
    for node in _contract._nodes(tree):
        leaves = [n[0] for n in _contract._nodes(node) if not n[1]]
        if any(_contract._leaf(t)[0] is None or _contract._leaf(t)[0][0] == 'var'
               for t in leaves):
            continue
        tokens = _contract._tokens_of(node)
        v = _f64(tokens)
        if v is not None and (v not in parts or len(tokens) < len(parts[v])):
            parts[v] = tokens
    held = _numbers(lhs)
    out, changed = [], False
    for t in rhs:
        try:
            new = abs(_contract.literal_value(t)) not in held
        except Exception:
            new = False
        v = _f64([t]) if new else None
        if v is not None and v != 0 and (v in parts or -v in parts):
            out += list(parts[v]) if v in parts else ['neg'] + list(parts[-v])
            changed = True
        else:
            out.append(t)
    return (tuple(lhs), tuple(out)) if changed else None


def run_judge(args, paths, corpora, results, cores, fallback):
    """The judge leg: the gate, then every SymPy answer and every SimpliPy arm's answers."""
    import platform

    import mpmath
    import simplipy
    passed, gate = run_gate(cores, fallback)
    with open(paths['summary']) as fh:
        summary = json.load(fh)
    meta = {'judgment': "simplipy.verify._monitor.judge_pair's steps for no engine, once per "
                        'rewrite: the rule judge (_contract.judge_rule, as verify_rule) on '
                        'input -> answer with the limits off, read as a whole answer per mode '
                        '(_whole_answer); the gate checks every verdict against judge_pair',
            'simplipy': simplipy.__version__,
            'tree_commit': os.environ.get('SIMPLIPY_TREE_COMMIT'),
            'mpmath': mpmath.__version__, 'python': platform.python_version(),
            'timeout_s': args.judge_timeout, 'rlimit_as_bytes': JUDGE_RLIMIT_AS,
            'workers': len(cores) if cores else JUDGE_WORKERS,
            'cores': list(cores) if cores else None,
            'sample': ({'k': args.judge_sample, 'seed': JUDGE_SAMPLE_SEED}
                       if args.judge_sample else None),
            'constants': ("one reading for SymPy's and SimpliPy's answers, the rule reading: "
                          'a <constant> of the input takes any value, one of the answer is '
                          "fitted to it (SymPy's Ck written back as <constant>)"),
            'sympy_input': ('the input as handed to SymPy: where it holds a root of odd or '
                            'non-integer index, every rootn(A, n) as pow(A, 1/n) '
                            '(sympy_judged_pair); else the input as it stands'),
            'undecided_verdicts': list(_undecided_verdicts())}
    if not passed:
        summary['judge'] = {'meta': meta, 'gate': {'passed': False, 'pairs': gate},
                            'void': True}
        with open(paths['summary'], 'w') as fh:
            json.dump(summary, fh, indent=1)
        print('the gate failed: the judge measurement is void (the summary records the gate)',
              flush=True)
        sys.exit(3)

    arrays = np.load(paths['arrays'])
    items = []  # (corpus, arm, row, pair or None, censoring status, constant map)
    for ci, tag in enumerate(CORPORA):
        corpus = corpora[tag]
        n = len(corpus)
        rows = range(n)
        if args.judge_sample and args.judge_sample < n:
            # the first K of a fixed permutation per corpus: a larger K extends a smaller one's
            # sample, so a judged checkpoint carries over
            order = np.random.default_rng([JUDGE_SAMPLE_SEED, ci]).permutation(n)
            rows = sorted(order[:args.judge_sample].tolist())
        for i in rows:
            dt, toks, status, named = results[tag]['sympy'][i]
            if status == 'ok':
                lhs, rhs, bridged = sympy_judged_pair(corpus[i], toks)
                pair = (tuple(lhs), tuple(rhs))
                info = {'bridged': bridged, 'named': named}
                # an answer equal to its input token for token is no rewrite: not judged
                items.append((tag, 'sympy', i, None, 'unchanged', info) if pair[0] == pair[1]
                             else (tag, 'sympy', i, pair, None, info))
            else:
                items.append((tag, 'sympy', i, None, status, None))
            for label in ARM_CALLS:  # the arms; the sweep's budgets are not judged
                pair = (tuple(corpus[i]), tuple(results[tag]['modes'][label]['outputs'][i]))
                items.append((tag, label, i, None, 'unchanged', None) if pair[0] == pair[1]
                             else (tag, label, i, pair, None, None))
    pairs = [it[3] for it in items if it[3] is not None]
    t0 = time.time()
    judged = run_judgments(pairs, cores, fallback, paths['judge_pkl'],
                           timeout=args.judge_timeout)
    # the second pass: each refused rewrite again, its computed numbers restored (``_restored``)
    restored = {}
    for p in dict.fromkeys(pairs):
        if judged[p].get('status') == 'ok' and False in (judged[p].get(m) for m in JUDGE_MODES):
            r = _restored(p)
            if r is not None:
                restored[p] = r
    judged = run_judgments(list(dict.fromkeys(restored.values())), cores, fallback,
                           paths['judge_pkl'], label='[restored]', timeout=args.judge_timeout)
    wall = time.time() - t0

    out = {'meta': meta, 'gate': {'passed': True, 'pairs': gate}, 'void': False}
    unique = list(dict.fromkeys(pairs))
    secs = np.array([judged[p]['seconds'] for p in unique if judged[p].get('status') == 'ok'],
                    float)
    statuses = [judged[p].get('status') for p in unique]
    out['cost'] = {
        'pairs': len(pairs), 'unique_pairs': len(unique),
        'restored_pairs': len(set(restored.values())),
        'timeouts': sum(s == 'timeout' for s in statuses),
        'errors': sum(s not in ('ok', 'timeout') for s in statuses),
        'wall_s_this_run': wall,
        'judge_s_total': float(secs.sum()) if len(secs) else 0.0,
        'judge_s_mean': float(secs.mean()) if len(secs) else 0.0,
        'judge_s_p50': float(np.median(secs)) if len(secs) else 0.0,
        'judge_s_p95': float(np.percentile(secs, 95)) if len(secs) else 0.0,
        'judge_s_max': float(secs.max()) if len(secs) else 0.0}
    counts, examples, control = {}, [], []
    for tag, arm, i, pair, cens, info in items:
        per_mode = counts.setdefault(tag, {}).setdefault(
            arm, {m: _new_counts(arm == 'sympy') for m in JUDGE_MODES})
        for m in JUDGE_MODES:
            c = per_mode[m]
            c['rows'] += 1
            if pair is None and cens == 'unchanged':
                c['unchanged'] += 1
                continue
            if pair is None:
                c['censored'] += 1
                c['censored_by_status'][cens] = c['censored_by_status'].get(cens, 0) + 1
                continue
            res = judged[pair]
            v = _verdict(res, m)
            c['judged'] += 1
            c[v] += 1
            if v == 'undecided':
                reason = _undecided_reason(res, m)
                c['undecided_by_reason'][reason] = c['undecided_by_reason'].get(reason, 0) + 1
                c['undecided_timeout' if reason == 'timeout' else 'undecided_error'
                  if reason == 'error' else 'undecided_fail_closed'
                  if reason.startswith('refused') else 'undecided_no_answer'] += 1
            bridged = info.get('bridged') if arm == 'sympy' else False
            change = None
            if v == 'refused':
                change = res.get('change') or 'none'
                if bridged is None:
                    change = 'bridge-failed'  # out of the headline
                c['refused_change'][change] = c['refused_change'].get(change, 0) + 1
                for seen_change in res.get('changes_seen') or ():
                    c['refused_with_point'][seen_change] += 1
                kind = _kind_key(res)
                c['refused_by_kind'][kind] = c['refused_by_kind'].get(kind, 0) + 1
                if _new_number(pair):
                    c['refused_new_number'] += 1
                    c['refused_new_number_value_change'] += change in HEADLINE_CHANGES
                if pair in restored:
                    c['refused_restorable'] += 1
                    again = judged.get(restored[pair], {})
                    if again.get('status') == 'ok' and again.get(m) is True:
                        c['refused_fold_only'] += 1
                        c['refused_value_change_fold_only'] += change in HEADLINE_CHANGES
                        change = 'fold-only'  # no example: its spelling alone is refused
            if arm == 'sympy':
                if arrays[f'{tag}/sympy/ratio'][i] < 1:
                    c['wins_judged'] += 1
                    c['wins_refused'] += v == 'refused'
                c['from_bridge'] += bridged is True
                c['bridge_failed'] += bridged is None
                if v == 'refused':
                    c['refused_from_bridge'] += bridged is True
                    c['refused_value_change_from_bridge'] += bridged is True \
                        and change in HEADLINE_CHANGES
                    c['refused_bridge_failed'] += bridged is None
                    if m == 'strict' and change in HEADLINE_CHANGES:
                        examples.append((len(pair[0]) + len(pair[1]), tag, i, pair, info,
                                         _verdict(res, 'permissive'), _kind_key(res),
                                         res['witness'][0]))
            elif arm.split('_')[0] == m and v != 'allowed':
                control.append({'corpus': tag, 'arm': arm, 'row': i, 'mode': m, 'verdict': v,
                                'input': ' '.join(pair[0]), 'answer': ' '.join(pair[1]),
                                'status': res.get('status'), 'why': res.get(f'{m}_why'),
                                'kind': _kind_key(res) if v == 'refused' else None,
                                'undecided': (_undecided_reason(res, m) if v == 'undecided'
                                              else None),
                                'change': change, 'witness': res.get('witness')})
    for tag in counts:
        for arm in counts[tag]:
            for m in JUDGE_MODES:
                c = counts[tag][arm][m]
                # shares of the answers (rows not censored), unchanged answers included
                c['answers'] = c['rows'] - c['censored']
                parts = ('allowed', 'refused', 'undecided', 'censored', 'unchanged')
                assert sum(c[k] for k in parts) == c['rows'], (tag, arm, m, c)
                a, j = max(c['answers'], 1), max(c['judged'], 1)
                changed = sum(c['refused_change'][k] for k in HEADLINE_CHANGES)
                # refusals whose strongest point is one the semantics leave to the answer
                excluded = sum(c['refused_change'][k] for k in EXCLUDED_CHANGES)
                c.update({'allowed_share': c['allowed'] / a, 'refused_share': c['refused'] / a,
                          'undecided_share': c['undecided'] / a,
                          'unchanged_share': c['unchanged'] / a,
                          'censored_share': c['censored'] / max(c['rows'], 1),
                          'refused_share_of_judged': c['refused'] / j,
                          'refused_value_change': changed,
                          'refused_value_change_share': changed / a,
                          'refused_fold_only_share': c['refused_fold_only'] / a,
                          'refused_excluded_only': excluded,
                          'refused_excluded_only_share': excluded / a,
                          # the headline without the refusals of a number's spelling alone
                          'refused_value_change_not_fold': changed
                          - c['refused_value_change_fold_only'],
                          'refused_value_change_not_fold_share':
                          (changed - c['refused_value_change_fold_only']) / a,
                          'refused_by_kind': dict(sorted(c['refused_by_kind'].items(),
                                                         key=lambda kv: -kv[1]))})
                if 'wins_judged' in c:
                    c['wins_refused_share'] = c['wins_refused'] / max(c['wins_judged'], 1)
    out['counts'] = counts
    out['control_not_allowed'] = _control_detail(control)
    with open(paths['control'], 'w') as fh:
        json.dump(control, fh, indent=1)
    out['examples'] = _render_examples(examples)
    summary['judge'] = out
    with open(paths['summary'], 'w') as fh:
        json.dump(summary, fh, indent=1)
    print(f"summary (judge) -> {paths['summary']}", flush=True)
    for tag in counts:
        for arm in counts[tag]:
            for m in JUDGE_MODES:
                c = counts[tag][arm][m]
                ch = ' '.join(f'{k} {n}' for k, n in c['refused_change'].items() if n)
                bridge = (f"; from the bridged input {c['from_bridge']}, refused "
                          f"{c['refused_from_bridge']}, headline "
                          f"{c['refused_value_change_from_bridge']}, bridge failed "
                          f"{c['bridge_failed']}") if arm == 'sympy' else ''
                print(f"  judge {tag}/{arm}/{m}: rows {c['rows']} = censored {c['censored']} "
                      f"+ unchanged {c['unchanged']} + allowed {c['allowed']} + refused "
                      f"{c['refused']} + undecided {c['undecided']}; headline "
                      f"{c['refused_value_change_not_fold']} (refusals by strongest point: "
                      f"{ch or '-'}; fold only {c['refused_fold_only']}, of the headline "
                      f"{c['refused_value_change_fold_only']}; new number "
                      f"{c['refused_new_number']}{bridge}); undecided "
                      f"{c['undecided_by_reason'] or '-'}", flush=True)
    print(f"  judge cost: {out['cost']}", flush=True)
    print(f'  control: {len(control)} SimpliPy answers not allowed in their own mode, in full in '
          f"{paths['control']}", flush=True)


def _control_detail(control, k=50):
    """The SimpliPy answers not allowed in their own mode: their count by the judge's kind and by
    what its points show, and the first ``k`` in full (each with its kind, its points' float64
    reading and its witnesses); every one is in ``CONTROL_NAME``."""
    by_kind, by_change = {}, {}
    for item in control:
        by_kind[item['kind']] = by_kind.get(item['kind'], 0) + 1
        by_change[item['change']] = by_change.get(item['change'], 0) + 1
    return {'count': len(control),
            'by_kind': dict(sorted(by_kind.items(), key=lambda kv: -kv[1])),
            'by_change': by_change, 'items': control[:k]}


def _render_examples(examples, k=6, per_corpus=3):
    """A few short SymPy rewrites ``strict`` refuses whose value changes at a point the judge
    read, in infix, one per input and at most ``per_corpus`` per corpus, each with that point and
    both sides' doubles there. The input is shown as judged (as handed to SymPy), its k-th
    constant named Ck as SymPy named it, and SymPy's answer with its own names; at the point,
    the answer's constants carry the values the judge fitted. Order: those the judge refutes over
    the reals (verdict KILL) first, among them a change of kind (the answer infinite or
    undefined) before a change of value, then the shortest."""
    if not examples:
        return []
    engine = load_engine()
    out, seen, per = [], set(), {}
    for size, tag, i, (lhs, rhs), info, vp, why, wit in sorted(examples, key=lambda e: (
            not e[6].startswith('KILL'), e[7]['change'] != 'class', e[:3])):
        if len(out) >= k:
            break
        if lhs in seen or per.get(tag, 0) >= per_corpus:
            continue
        seen.add(lhs)
        wits = [wit]
        per[tag] = per.get(tag, 0) + 1
        number = iter(range(1, len(lhs) + 1))
        named_in = [f'C{next(number)}' if t == '<constant>' else t for t in lhs]
        named_out = list(info.get('named') or rhs)
        try:
            infix_in, infix_out = engine.to_infix(named_in), engine.to_infix(named_out)
        except Exception:
            infix_in, infix_out = ' '.join(named_in), ' '.join(named_out)
        at, fitted = {}, {}
        for slot, v in wits[0]['point'].items():
            if slot.startswith('?'):
                at[f'x{slot[1:]}'] = v
            elif slot.startswith('<C_L'):
                at[f'C{int(slot[4:-1]) + 1}'] = v
            elif slot.startswith('<C_R'):
                fitted[int(slot[4:-1])] = v
        out.append({'corpus': tag, 'row': i, 'input': infix_in, 'sympy': infix_out,
                    'bridged': bool(info.get('bridged')),
                    'strict': 'refused', 'permissive': vp, 'kind': why,
                    'witness': {'at': at, 'answer_constants': [fitted[j] for j in sorted(fitted)],
                                'input_f64': wits[0]['input'],
                                'sympy_f64': wits[0]['answer'], 'change': wits[0]['change'],
                                'f6': wits[0]['f6']}})
    return out


# ------------------------------------------------------------------------ driver
def resolve_corpora(limit):
    try:
        from symbolic_data.resolver import resolve
    except ImportError:
        sys.exit('corpora resolve through symbolic-data: pip install symbolic-data')
    artifact = resolve(CORPUS_ARTIFACT)
    corpora = {}
    for tag, fname in CORPUS_FILES.items():
        with open(artifact.paths[fname], 'rb') as fh:
            rows = pickle.load(fh)
        corpora[tag] = rows[:limit] if limit else rows
        print(f'{tag}: {len(corpora[tag])} rows ({fname})', flush=True)
    return corpora, {'artifact': CORPUS_ARTIFACT, 'version': artifact.version,
                     'revision': artifact.revision}


def engine_meta():
    """What ran: the engine, its pin and its files' digests, and the stack."""
    import hashlib
    import platform

    import simplipy
    import sympy
    from simplipy.asset_manager import get_path
    cfg = get_path(simplipy.DEFAULT_ENGINE, install=True,
                   manifest_revision=simplipy.DEFAULT_ENGINE_REVISION)
    root = os.path.dirname(cfg)
    digests = {}
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if os.path.isfile(p):
            with open(p, 'rb') as fh:
                digests[name] = hashlib.sha256(fh.read()).hexdigest()
    return {'engine': simplipy.DEFAULT_ENGINE,
            'engine_revision': simplipy.DEFAULT_ENGINE_REVISION,
            'engine_files_sha256': digests, 'simplipy': simplipy.__version__,
            'tree_commit': os.environ.get('SIMPLIPY_TREE_COMMIT'),
            'sympy': sympy.__version__, 'numpy': np.__version__,
            'python': platform.python_version(), 'reps': REPS,
            'sympy_timeout_s': SYMPY_TIMEOUT_S,
            'sympy_timed': 'building the SymPy expression and simplify(), under the cap'}


def main():
    parser = argparse.ArgumentParser(
        description='The published SimpliPy-vs-SymPy benchmark: three arms (strict and '
                    'permissive at the default call, sympy under a 1 s cap), three corpora, '
                    'the search-budget sweep on the unmasked leg, and the judge leg.')
    parser.add_argument('--limit', type=int, default=None,
                        help='slice every corpus to its first N rows (smoke runs)')
    parser.add_argument('--out', default=None,
                        help='directory for summary + figures + checkpoints '
                             '(default: the repo paths)')
    parser.add_argument('--simplipy-core', type=int, default=None,
                        help='pin the main process (the SimpliPy arms) to this core')
    parser.add_argument('--sympy-cores', default=None,
                        help='one SymPy worker per listed core, pinned (e.g. 1,3-15)')
    parser.add_argument('--rescore', action='store_true',
                        help='rescore and redraw from the results checkpoint')
    parser.add_argument('--resume', action='store_true',
                        help='keep the corpus legs the results checkpoint holds whole and run '
                             'the rest')
    parser.add_argument('--judge', action='store_true',
                        help='the judge leg, from the results checkpoint')
    parser.add_argument('--judge-cores', default=None,
                        help='one judge worker per listed core, pinned')
    parser.add_argument('--judge-sample', type=int, default=0,
                        help='judge a random sample of K rows per corpus (0: every row)')
    parser.add_argument('--judge-timeout', type=float, default=JUDGE_TIMEOUT_S,
                        help='seconds per judgment; past it the rewrite is undecided')
    args = parser.parse_args()

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        base, figdir = args.out, args.out
    else:
        base, figdir = HERE, os.path.join(REPO, 'docs', 'assets', 'benchmarks')
    paths = {'summary': os.path.join(base, SUMMARY_NAME),
             'results': os.path.join(base, RESULTS_PKL_NAME),
             'arrays': os.path.join(base, ARRAYS_NAME),
             'judge_pkl': os.path.join(base, JUDGE_PKL_NAME),
             'control': os.path.join(base, CONTROL_NAME)}

    fallback = os.sched_getaffinity(0)
    if args.simplipy_core is not None:
        os.sched_setaffinity(0, {args.simplipy_core})
    corpora, corpus_meta = resolve_corpora(args.limit)

    if args.judge:
        for key in ('results', 'arrays', 'summary'):
            if not os.path.exists(paths[key]):
                sys.exit(f'the judge leg reads the timed run: {paths[key]} is missing')
        with open(paths['results'], 'rb') as fh:
            results = pickle.load(fh)
        run_judge(args, paths, corpora, results, parse_cores(args.judge_cores), fallback)
        return

    if args.rescore:
        with open(paths['results'], 'rb') as fh:
            results = pickle.load(fh)
    else:
        sympy_cores = parse_cores(args.sympy_cores)
        results = {}
        if args.resume and os.path.exists(paths['results']):
            with open(paths['results'], 'rb') as fh:
                kept = pickle.load(fh)
            # a corpus leg is kept whole or not at all, and only for the same rows
            results = {tag: kept[tag] for tag in CORPORA if tag in kept
                       and len(kept[tag]['sympy']) == len(corpora[tag])}
            print(f'resumed the legs of {sorted(results)} from {paths["results"]}', flush=True)
        for tag in CORPORA:
            if tag in results:
                continue
            corpus = corpora[tag]
            print(f'== {tag}: {len(corpus)} rows  load {os.getloadavg()[0]:.2f}', flush=True)
            sympy_res = run_sympy(corpus, tag, sympy_cores, fallback)
            modes = {}
            calls = dict(ARM_CALLS, **(SWEEP_CALLS if tag == 'unmasked' else {}))
            for label, kwargs in calls.items():
                modes[label] = run_simplipy(corpus, f'{tag}/{label}', kwargs,
                                            status=label in DEFAULT_CALLS)
            results[tag] = {'sympy': sympy_res, 'modes': modes}
            with open(paths['results'], 'wb') as fh:  # checkpoint after each leg
                pickle.dump(results, fh)
        print(f'timed legs done  load {os.getloadavg()[0]:.2f}', flush=True)

    arrays, per_arm = score(corpora, results)
    np.savez_compressed(paths['arrays'], **arrays)
    stats = compute_stats(arrays)
    meta = dict(engine_meta(), corpora=corpus_meta,
                rows={t: len(corpora[t]) for t in CORPORA},
                simplipy_core=args.simplipy_core, sympy_cores=args.sympy_cores,
                sympy_workers=(len(parse_cores(args.sympy_cores)) if args.sympy_cores
                               else SYMPY_WORKERS))
    if args.rescore:  # the answers and times are the timed tree's; the scoring is this tree's
        meta['scoring_commit'] = os.environ.get('SIMPLIPY_SCORING_COMMIT')
    summary = {'meta': meta, 'arms': per_arm, 'stats': stats}
    if args.rescore and os.path.exists(paths['summary']):  # the judge leg's result stays
        with open(paths['summary']) as fh:
            old = json.load(fh)
        if 'judge' in old:
            summary['judge'] = old['judge']
    with open(paths['summary'], 'w') as fh:
        json.dump(summary, fh, indent=1)
    print(f"summary -> {paths['summary']}", flush=True)
    for path in make_figures(arrays, stats, figdir):
        print(f'figure -> {path}', flush=True)


if __name__ == '__main__':
    main()
