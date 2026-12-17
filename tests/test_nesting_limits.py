"""THE NESTING LIMITS: every method that takes an expression refuses one nested deeper than the limits
allow, with one ``ValueError`` that names the measure over its limit, its value and the limit.

Two measures, counted in one pass before anything walks the expression's tree:

* the EXPLICIT depth: the nodes on the longest path from the root to a leaf, every operator one
  level, a tagged bag one level, a section marker none (``sin(x1)`` is 2);
* the COLLAPSED depth: the same, except that a ``+`` or ``-`` directly under a ``+``, ``-`` or
  ``<add>``, and a ``*`` or ``/`` directly under a ``*``, ``/`` or ``<mul>``, adds no level
  (``x1 - x2 - x3 - x4`` is explicit 4, collapsed 2).

An expression is read when its collapsed depth is at most 200 and its explicit depth at most 480.
Within both, the deepest inputs run on a thread of 1.5 MiB of stack through every method (the
guard below, run in a child process so a regression fails its test instead of the test run);
the documented promise is every thread of at least 2,000,000 bytes.
"""
import inspect
import json
import os
import random
import subprocess
import sys

import pytest
import yaml

from simplipy import SimpliPyEngine
from test_new_heads import VOCAB32

COLLAPSED, EXPLICIT = 200, 480


@pytest.fixture(scope='module')
def engine() -> SimpliPyEngine:
    """The vocab32 operators and defined functions with no rules: the readers and the core on
    their own."""
    config = yaml.safe_load(open(VOCAB32))
    return SimpliPyEngine(operators=config['operators'], rules=[], rules_permissive=[],
                          defined_functions=config['defined_functions'])


def depths(engine: SimpliPyEngine, spelling) -> tuple[int, int]:
    tokens = spelling.split() if isinstance(spelling, str) else list(spelling)
    return tuple(engine._core.nesting_depths(tokens))


# ------------------------------------------------------------------ the two measures

@pytest.mark.parametrize('spelling, explicit, collapsed', [
    ('x1', 1, 1),
    ('sin x1', 2, 2),
    ('+ x1 * x2 x3', 3, 3),
    ('- - - x1 x2 x3 x4', 4, 2),
    ('- x1 - x2 - x3 x4', 4, 2),
    ('* x1 / x2 * x3 x4', 4, 2),
    ('- x1 * x2 / x3 x4', 4, 3),
    ('sin + x1 + x2 sin x3', 5, 4),
    ('neg neg neg x1', 4, 4),
    ('<add> x1 x2 x3 </add>', 2, 2),
    ('<add> x1 <sub> x2 x3 </add>', 2, 2),
    ('<mul> x1 <add> x2 x3 </add> </mul>', 3, 3),
    ('<add> x1 <add> x2 x3 </add> </add>', 3, 2),
    ('+ x1 <add> x2 x3 </add>', 3, 2),
    ('+ <mul> x1 x2 </mul> sin x3', 3, 3),
])
def test_the_measures_count_as_documented(engine, spelling, explicit, collapsed) -> None:
    assert depths(engine, spelling) == (explicit, collapsed)


def test_a_defined_function_counts_as_its_definition(engine) -> None:
    # vocab32 defines sec(x) = inv(cos(x)): its argument stands two levels below the call
    assert depths(engine, 'sec x1') == (3, 3)
    assert depths(engine, 'sec sec x1') == (5, 5)
    for spelling in ['sec sec x1', '* x1 sec + x2 sec x3', '<add> x1 sec <mul> x2 x3 </mul> </add>']:
        counted = depths(engine, spelling)
        expanded = depths(engine, engine._expand_defined(spelling.split()))
        assert counted[0] >= expanded[0] and counted[1] >= expanded[1], spelling


SUM, PRODUCT = {'+', '-', '<add>'}, {'*', '/', '<mul>'}
BAGS = {'<add>': '</add>', '<mul>': '</mul>', '<max>': '</max>', '<min>': '</min>'}


def reference(tokens: list[str], arity: dict[str, int]) -> tuple[int, int]:
    """The two depths, counted from a tree built first: the measures' definitions, read directly."""
    pos = 0

    def node():
        nonlocal pos
        t = tokens[pos]
        pos += 1
        if t in BAGS:
            kids = []
            while tokens[pos] != BAGS[t]:
                if tokens[pos] in ('<sub>', '<div>'):
                    pos += 1
                    continue
                kids.append(node())
            pos += 1
            return (t, kids)
        return (t, [node() for _ in range(arity.get(t, 0))])

    def family(t):
        return 'sum' if t in SUM else 'product' if t in PRODUCT else None

    tree, best = node(), [0, 0]
    stack = [(tree, 1, 1)]
    while stack:
        (t, kids), e, c = stack.pop()
        best = [max(best[0], e), max(best[1], c)]
        for k in kids:
            joins = family(k[0]) is not None and family(k[0]) == family(t)
            stack.append((k, e + 1, c + (0 if joins else 1)))
    return tuple(best)


def random_tree(rng: random.Random, depth: int, ops: list[tuple[str, int]], budget: list[int]) -> list[str]:
    """A random expression of at most `depth` levels, its operators drawn while `budget` lasts."""
    if depth <= 1 or budget[0] <= 0 or rng.random() < 0.1:
        return [rng.choice(['x1', 'x2', 'x3', '2', '-1.5'])]
    budget[0] -= 1
    op, a = rng.choice(ops)
    out = [op]
    for _ in range(a):
        out += random_tree(rng, depth - 1, ops, budget)
    return out


def test_the_measures_agree_with_a_tree_built_first(engine) -> None:
    arity = {k: v for k, v in engine.operator_arity.items() if k not in engine.defined_functions}
    ops = [(k, v) for k, v in sorted(arity.items()) if v in (1, 2)]
    weighted = ops + [('+', 2), ('-', 2), ('*', 2), ('/', 2)] * 6
    rng = random.Random(20261217)
    for i in range(600):
        tokens = random_tree(rng, rng.randint(2, 60), weighted, [rng.randint(1, 300)])
        assert depths(engine, tokens) == reference(tokens, arity), tokens
        if i % 4 == 0:
            tagged = engine.to_tagged(tokens)
            assert depths(engine, tagged) == reference(tagged, arity), tagged


# ------------------------------------------------------------------ the limits at every method

def right(ops: list[str]) -> list[str]:
    """A right-nested chain of `ops` over x1, closed by x2: `- x1 / x1 - x1 ... x2`."""
    out = []
    for op in ops:
        out += [op, 'x1'] if op not in ('neg', 'sin') else [op]
    return out + ['x2']


def collapsed_at(d: int) -> list[str]:
    """Collapsed and explicit depth d: `-` and `/` alternate, so every level counts."""
    return right([('-', '/')[k % 2] for k in range(d - 1)])


def explicit_at(d: int) -> list[str]:
    """Explicit depth d, collapsed 2: a right-nested chain of `-`."""
    return right(['-'] * (d - 1))


def methods(engine: SimpliPyEngine):
    """Every public method that takes an expression, each called on token list `t` (the infix
    readers, and `number_form`, which reads text as an expression, on its infix spelling), and the
    public functions of `simplipy.normalization` that take one. `number_form` answers whether the
    text reads as one number: an expression with variables reads, and is none, which its
    `ValueError` says after the reading; any other error, the nesting limits' among them, is
    raised."""
    from simplipy import normalization

    def infix(t):
        return engine.prefix_to_infix(t)

    def number_form(t):
        try:
            return engine.number_form(infix(t))
        except ValueError as error:
            if str(error).endswith('does not read as one number'):
                return None
            raise
    return {
        'simplify': lambda t: engine.simplify(t),
        'simplify strict': lambda t: engine.simplify(t, mode='strict'),
        'simplify permissive': lambda t: engine.simplify(t, mode='permissive'),
        'prettify': lambda t: engine.prettify(t),
        'complexity': lambda t: engine.complexity(t),
        'written_complexity': lambda t: engine.written_complexity(t),
        'to_prefix': lambda t: engine.to_prefix(t),
        'to_infix': lambda t: engine.to_infix(t),
        'to_tagged': lambda t: engine.to_tagged(t),
        'to_realization': lambda t: engine.to_realization(t),
        'prefix_to_infix': lambda t: engine.prefix_to_infix(t),
        'convert_expression': lambda t: engine.convert_expression(t),
        'evaluate_constants': lambda t: engine.evaluate_constants(t),
        'expression_variables': lambda t: engine.expression_variables(t),
        'mask': lambda t: engine.mask(t),
        'as_code': lambda t: engine.as_code(t),
        'as_callable': lambda t: engine.as_callable(t),
        'operators_to_realizations': lambda t: engine.operators_to_realizations(t),
        'realizations_to_operators': lambda t: engine.realizations_to_operators(t),
        'infix_to_prefix': lambda t: engine.infix_to_prefix(infix(t)),
        'read_infix': lambda t: engine.read_infix(infix(t)),
        'simplify infix': lambda t: engine.simplify(infix(t)),
        'number_form': number_form,
        'normalization.to_expression': lambda t: normalization.to_expression(t, engine),
        'normalization.to_skeleton': lambda t: normalization.to_skeleton(t, engine),
    }


METHODS = sorted(methods(None))
# the guard runs is_valid too: it reads every expression, and answers False past a limit
GUARDED = METHODS + ['is_valid']


def test_the_list_holds_every_public_method_that_takes_an_expression() -> None:
    # a new method whose first parameter is an expression (or a number, which may be text read as
    # an expression), and a new function of `simplipy.normalization` whose first parameter is an
    # expression, joins the table above, or fails here
    from simplipy import normalization
    reading = ('expression', 'prefix_expression', 'tokens', 'prefix_expr', 'infix_expression',
               'number')
    taking = set()
    for owner, prefix, skip in ((SimpliPyEngine, '', 1), (normalization, 'normalization.', 0)):
        for name in dir(owner):
            fn = getattr(owner, name)
            if name.startswith('_') or not callable(fn) or isinstance(fn, type):
                continue
            if owner is normalization and getattr(fn, '__module__', None) != normalization.__name__:
                continue
            try:
                params = list(inspect.signature(fn).parameters)[skip:skip + 1]
            except (TypeError, ValueError):
                continue
            if params and params[0] in reading:
                taking.add(prefix + name)
    listed = {m.split()[0] for m in METHODS}
    assert taking - {'is_valid'} == listed, (taking - listed, listed - taking)


@pytest.mark.parametrize('method', METHODS)
def test_every_method_reads_an_expression_at_both_limits(engine, method) -> None:
    call = methods(engine)[method]
    for tokens in (collapsed_at(COLLAPSED), explicit_at(EXPLICIT)):
        call(tokens)


@pytest.mark.parametrize('method', METHODS)
def test_every_method_refuses_an_expression_past_a_limit(engine, method) -> None:
    call = methods(engine)[method]
    for tokens, named in ((collapsed_at(COLLAPSED + 1), 'its collapsed depth is 201 and the limit is 200'),
                          (explicit_at(EXPLICIT + 1), 'its explicit depth is 481 and the limit is 480')):
        with pytest.raises(ValueError, match='expression nested too deeply') as refused:
            call(tokens)
        assert named in str(refused.value), (method, str(refused.value))


def test_is_valid_answers_false_past_a_limit(engine) -> None:
    # a predicate: the limits are part of validity, as the 4,096-token cap is
    assert engine.is_valid(collapsed_at(COLLAPSED)) and engine.is_valid(explicit_at(EXPLICIT))
    assert not engine.is_valid(collapsed_at(COLLAPSED + 1))
    assert not engine.is_valid(explicit_at(EXPLICIT + 1))
    assert not engine.is_valid('x1 - (' * EXPLICIT + 'x2' + ')' * EXPLICIT)  # explicit 481


def test_a_rule_side_past_a_limit_is_refused_naming_the_set_the_rule_and_the_side() -> None:
    operators = yaml.safe_load(open(VOCAB32))['operators']
    deep, plain = explicit_at(EXPLICIT + 1), [['+', 'x1', '0'], ['x1']]
    with pytest.raises(ValueError, match=r"^rules: the strict set's rule at index 1 \(left side\): "
                                         r"expression nested too deeply: its explicit depth is 481"):
        SimpliPyEngine(operators=operators, rules=[plain, [deep, ['x1']]], rules_permissive=[])
    with pytest.raises(ValueError, match=r"^rules: the permissive set's rule at index 0 \(right side\): "
                                         r"expression nested too deeply"):
        SimpliPyEngine(operators=operators, rules=[], rules_permissive=[[['x1'], deep]])


def test_a_rule_file_past_a_limit_is_named(tmp_path) -> None:
    from test_mode_rulesets import write_artifact
    deep = explicit_at(EXPLICIT + 1)
    strict = write_artifact(tmp_path, rules=[[deep, ['x1']]])
    with pytest.raises(ValueError, match=r"^rules: the strict set's rule at index 0 \(left side\): .*; "
                                         r"the strict set was read from '.*rules\.json'$"):
        SimpliPyEngine.from_config(strict)
    permissive = write_artifact(tmp_path, rules=[], corpus=[[['x1'], deep]])
    with pytest.raises(ValueError, match=r"^rules: the permissive set's rule at index 0 \(right side\): .*; "
                                         r"the permissive set was read from '.*rules_permissive\.json'$"):
        SimpliPyEngine.from_config(permissive)
    # a set deferred to its first use is refused there, naming its file too
    with pytest.warns(UserWarning, match='NO simplification rules'):
        lazy = SimpliPyEngine.from_config(permissive, modes=('strict',))
    with pytest.raises(ValueError, match=r"^rules: the permissive set's rule at index 0 \(right side\): .*; "
                                         r"the permissive set was read from '.*rules_permissive\.json'$"):
        lazy.simplify('x1 + 0', mode='permissive')


def test_an_answer_past_a_limit_is_the_input_as_written(engine) -> None:
    """THE CLOSURE OF `simplify`: an input at the collapsed limit whose canonical form is a level
    deeper (the core's answer passes the limit) answers the input as it was written, in every
    dialect and container, and the status names 'nesting'; the core's own answer is `None`."""
    import numpy as np
    deep = collapsed_at(COLLAPSED)
    assert depths(engine, deep) == (COLLAPSED, COLLAPSED)
    assert engine._core.ac_simplify_in_mode(deep, 48, 'explicit', None, rule_mode='default') is None
    for written in (deep, tuple(deep), engine.to_tagged(deep), engine.prefix_to_infix(deep)):
        answer, status = engine.simplify(written, return_status=True)
        assert answer == written and type(answer) is type(written)
        assert 'nesting' in status.caps and status.interrupted
    array = np.array(deep)
    assert (engine.simplify(array) == array).all()
    # every method reads the answer, and the methods built on simplify read the input again
    for method in ('to_prefix', 'to_infix', 'complexity', 'is_valid'):
        getattr(engine, method)(engine.simplify(deep))
    from simplipy.normalization import to_expression, to_skeleton
    to_expression(deep, engine=engine)
    to_skeleton(deep, engine=engine)
    # an answer within the limits is no fallback
    shallow = collapsed_at(6)
    answer, status = engine.simplify(shallow, return_status=True)
    assert answer != shallow and 'nesting' not in status.caps


def test_an_infix_answer_is_measured_as_the_reader_reads_it(engine) -> None:
    """THE CLOSURE OF `simplify` IN INFIX: the text reads as a tree of its own, which can be deeper
    than the tokens of the same answer. A fraction coefficient is written over the whole product
    (`5*(...)/21` is a division of the product), so a sum at the explicit limit as tokens reads one
    level past it as text: the infix answer is the input as written, the token answer is not."""
    terms = [f'x{i}*x{j}' for i in range(1, 33) for j in range(i + 1, 33)][:EXPLICIT - 2]
    text = f"5/21*({' + '.join(terms)})"
    tokens = engine.simplify(list(engine.read_infix(text)))
    assert depths(engine, tokens)[0] == EXPLICIT  # within, as tokens
    answer, status = engine.simplify(text, return_status=True)
    assert answer == text and 'nesting' in status.caps
    # one term fewer: the text reads exactly at the limit, and is the answer
    shorter = f"5/21*({' + '.join(terms[:-1])})"
    answer, status = engine.simplify(shorter, return_status=True)
    assert answer != shorter and 'nesting' not in status.caps
    assert depths(engine, engine.read_infix(answer))[0] == EXPLICIT


def test_a_display_past_a_limit_is_the_input_as_written(engine) -> None:
    """THE CLOSURE OF `prettify`, which collects like terms as the canonical form does
    (`x1 + x1 + x2` is `2*x1 + x2`, a product inside the sum): at the collapsed limit the display
    passes it, and the input is returned as written, in the form asked for."""
    deep = right(['sin', '*'] * 99)[:-1] + ['+', 'x1', '+', 'x1', 'x2']
    assert depths(engine, deep)[1] == COLLAPSED
    assert engine._core.prettify(deep, 3, 'explicit', None, rule_mode='default') is None
    assert engine.prettify(deep) == deep
    assert engine.prettify(deep, form='tagged') == engine.to_tagged(deep)
    text = engine.prefix_to_infix(deep)
    assert engine.prettify(text) == text
    assert engine.prettify(deep[3:]) != deep[3:]  # two levels shallower: the display itself


@pytest.mark.parametrize('leaf', [['*', '-1.5', 'x1'], ['*', '-1/3', 'x1'], ['-1.5'], ['-1/3']])
def test_an_infix_display_past_the_limits_as_read_is_refused(engine, leaf) -> None:
    """THE CLOSURE OF `prettify(form='infix')`: tokens at the collapsed limit with a negative number
    at the deepest leaf. The display passes the limit as read (the infix reader reads `-1.5` as
    `neg 1.5`, `-1/3` as `neg / 1 3`), and so does the input written as infix text, so the call
    raises rather than return text every method refuses; the input's own form answers."""
    import numpy as np
    tokens = ['sin'] * (COLLAPSED - depths(engine, leaf)[1]) + leaf
    assert depths(engine, tokens) == (COLLAPSED, COLLAPSED)
    with pytest.raises(ValueError, match='nested too deeply'):
        engine.read_infix(engine.to_infix(tokens))
    for spelling in (tokens, tuple(tokens), np.array(tokens), engine.to_tagged(tokens)):
        with pytest.raises(ValueError, match='cannot be written as infix within the nesting limits'):
            engine.prettify(spelling, form='infix')
        shown = engine.prettify(spelling)
        assert engine.complexity(shown) is not None
    # a positive fraction reads as deep as its token: its infix display is returned, and reads
    within = ['sin'] * (COLLAPSED - 2) + ['*', '1/3', 'x1']
    assert depths(engine, within) == (COLLAPSED, COLLAPSED)
    assert engine.read_infix(engine.prettify(within, form='infix'))


def test_as_code_compiles_every_depth_the_limits_admit(engine) -> None:
    import numpy as np
    x = np.linspace(-2.0, 2.0, 9)
    # a chain of 199 calls: one more than Python's parser nests in one expression
    f = engine.as_callable(['sin'] * 199 + ['x1'])
    ref = x.copy()
    for _ in range(199):
        ref = np.sin(ref)
    assert f(x).tobytes() == ref.tobytes()
    # explicit 480: 479 nested subtractions
    g = engine.as_callable(explicit_at(EXPLICIT))
    y = np.full_like(x, 2.0)
    acc = y.copy()
    for _ in range(EXPLICIT - 1):
        acc = x - acc
    assert g(x, y).tobytes() == acc.tobytes()
    # the code evaluates to the function, as before
    h = engine.code_to_lambda(engine.as_code('x1*exp(-x2) + 3'))
    assert h.__name__ == '<lambda>' and h(1.0, 0.0) == 4.0


# ------------------------------------------------------------------ the guard

def worst_inputs(engine: SimpliPyEngine) -> dict[str, list[str]]:
    """The inputs that need the most stack among those within both limits: a right-nested `-` chain
    (explicit only, the costliest link of every reader) joined to an alternation that changes family
    at every level (collapsed, the costliest level), each fitted to the largest size both limits
    admit."""
    def fit(make):
        best, key = None, None
        for n in range(1, 480):
            t = make(n)
            e, c = depths(engine, t)
            if e <= EXPLICIT and c <= COLLAPSED and (key is None or (c + e, c) > key):
                best, key = t, (c + e, c)
        return best

    def cycle(ops, n):
        return [ops[k % len(ops)] for k in range(n)]

    return {
        'sub chain, then neg/+ alternation': fit(
            lambda n: right(['-'] * max(EXPLICIT - 1 - n, 0) + cycle(['neg', '+'], n))),
        'sub chain, then -// alternation': fit(
            lambda n: right(['-'] * max(EXPLICIT - 1 - n, 0) + cycle(['/', '-'], n))),
        '-// alternation, then sub chain': fit(
            lambda n: right(cycle(['-', '/'], n) + ['-'] * max(EXPLICIT - 1 - n, 0))),
        '/ - - - - repeated': fit(lambda n: right(cycle(['/', '-', '-', '-', '-'], n))),
        'neg - - - - repeated': fit(lambda n: right(cycle(['neg', '-', '-', '-', '-'], n))),
        'sub chain': explicit_at(EXPLICIT),
        '-// alternation': collapsed_at(COLLAPSED),
    }


def quiet_crashes() -> None:
    """A child that overflows its stack dies without writing a core file (POSIX) or opening an error
    dialog (Windows)."""
    try:
        import resource
    except ImportError:
        import ctypes
        # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    else:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def on_a_thread(stack: int, run) -> None:
    """Run `run` on a new thread whose stack holds `stack` bytes. On Windows `threading.stack_size`
    sets the stack a thread commits, not the stack it reserves, which stays python.exe's 2,000,000
    bytes whenever the size asked is smaller (CPython's `Python/thread_nt.h` passes no
    `STACK_SIZE_PARAM_IS_A_RESERVATION`), so there the thread is created with that flag."""
    if sys.platform != 'win32':
        import threading
        threading.stack_size(stack)
        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        return
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    start = ctypes.WINFUNCTYPE(wintypes.DWORD, wintypes.LPVOID)
    kernel32.CreateThread.restype = wintypes.HANDLE
    kernel32.CreateThread.argtypes = [wintypes.LPVOID, ctypes.c_size_t, start, wintypes.LPVOID,
                                      wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    body = start(lambda _: run() or 0)
    handle = kernel32.CreateThread(None, stack, body, None, 0x00010000,  # a reservation
                                   ctypes.byref(wintypes.DWORD()))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)
    kernel32.CloseHandle(handle)


GUARD_CHILD = r'''
import json, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, sys.argv[3])
import yaml
from simplipy import SimpliPyEngine
from test_nesting_limits import methods, on_a_thread, quiet_crashes
quiet_crashes()
spec = json.load(open(sys.argv[1]))
config = yaml.safe_load(open(spec['vocab']))
engine = SimpliPyEngine(operators=config['operators'], rules=[], rules_permissive=[],
                        defined_functions=config['defined_functions'])
table = {**methods(engine), 'is_valid': engine.is_valid}
out = {}
def run():
    for name, tokens in spec['inputs'].items():
        for method in spec['methods']:
            try:
                table[method](tokens)
                out[f'{name} :: {method}'] = 'returned'
            except Exception as error:
                out[f'{name} :: {method}'] = f'{type(error).__name__}: {error}'[:200]
on_a_thread(int(sys.argv[2]), run)
print(json.dumps(out))
'''


def guard(tmp_path, inputs: dict, methods_: list[str], stack: int) -> subprocess.CompletedProcess:
    label = methods_[0].replace(' ', '_') if len(methods_) == 1 else 'all'
    spec = tmp_path / f'guard-{label}-{stack}.json'
    spec.write_text(json.dumps({'vocab': VOCAB32, 'inputs': inputs, 'methods': methods_}))
    return subprocess.run([sys.executable, '-c', GUARD_CHILD, str(spec), str(stack),
                           os.path.dirname(__file__)],
                          capture_output=True, text=True, timeout=3000,
                          env={**os.environ, 'PYTHONWARNINGS': 'ignore'})


def test_the_deepest_inputs_run_on_a_thread_of_one_and_a_half_mebibytes(engine, tmp_path) -> None:
    """THE DRIFT GUARD: the deepest inputs the limits admit, through every method, on a thread of
    1.5 MiB. Measured on the CI's wheels (the platform job runs it on Linux, macOS and Windows), they
    need at most 928 KiB on Linux x86-64, 912 KiB on macOS arm64 and 1,088 KiB on Windows x64 (the
    readers' `-` chain and the alternations; the rules add nothing); a change that grows the frames
    by about two thirds (by two fifths on Windows) fails here, before the documented promise (a
    thread of 2,000,000 bytes) breaks."""
    done = guard(tmp_path, worst_inputs(engine), GUARDED, 1536 * 1024)
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    out = json.loads(done.stdout.strip().splitlines()[-1])
    refused = {k: v for k, v in out.items() if v != 'returned'}
    assert not refused, refused


def test_the_guard_fails_on_a_thread_too_small(engine, tmp_path) -> None:
    """The guard can fail: on a thread of 768 KiB, half the guard's, the deepest input overflows the
    stack (the child dies), so what the guard measures is the thread's size, not luck."""
    inputs = {'sub chain, then neg/+ alternation': worst_inputs(engine)['sub chain, then neg/+ alternation']}
    done = guard(tmp_path, inputs, ['simplify'], 768 * 1024)
    assert done.returncode != 0, done.stdout[-500:]


UNDECLARED_POWER_CHILD = r'''
import json, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, sys.argv[2])
import yaml
from simplipy import SimpliPyEngine
from test_nesting_limits import on_a_thread, quiet_crashes
from test_new_heads import VOCAB32
quiet_crashes()
config = yaml.safe_load(open(VOCAB32))
engine = SimpliPyEngine(operators=config['operators'], rules=[], rules_permissive=[],
                        defined_functions=config['defined_functions'])
text = 'pow7(' * 4095 + 'x1' + ')' * 4095
calls = {
    'convert_expression': lambda: engine.convert_expression(['pow7'] * 4000 + ['x1']),
    'read_infix': lambda: engine.read_infix(text),
    'is_valid': lambda: engine.is_valid(text),
}
out = {}
def run():
    for name, call in calls.items():
        try:
            out[name] = repr(call())
        except Exception as error:
            out[name] = f'{type(error).__name__}: {error}'[:200]
on_a_thread(int(sys.argv[1]), run)
print(json.dumps(out))
'''


def test_an_undeclared_power_is_no_operator_to_any_reader() -> None:
    """A `pow<N>` the engine does not declare is a leaf to the nesting measure, so the converter may
    not read it as an operator: a chain of it measured depth 1 and overflowed a 1 MiB stack in the
    converter. Now the converter refuses it, on a thread of 1 MiB, in a child process."""
    done = subprocess.run([sys.executable, '-c', UNDECLARED_POWER_CHILD, str(1024 * 1024),
                           os.path.dirname(__file__)],
                          capture_output=True, text=True, timeout=600,
                          env={**os.environ, 'PYTHONWARNINGS': 'ignore'})
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out['convert_expression'].startswith('ValueError: undeclared operator "pow7"'), out
    assert out['read_infix'].startswith('ValueError: undeclared operator "pow7"'), out
    assert out['is_valid'] == 'False', out


POWER_CHAIN_CHILD = r'''
import json, os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, sys.argv[2])
import yaml
from simplipy import SimpliPyEngine
from test_nesting_limits import on_a_thread, quiet_crashes
quiet_crashes()
config = yaml.safe_load(open(os.path.join(sys.argv[2], 'fixtures', 'legacy_vocab_config.yaml')))
# the legacy table with `pow2` its only integer power: an exponent of 2**62 is 62 of them
operators = {k: v for k, v in config['operators'].items() if k not in ('pow3', 'pow4', 'pow5')}
engine = SimpliPyEngine(operators=operators, rules=[], rules_permissive=[])
power = str(2 ** 62)
text = '(' * 99 + 'x1' + ''.join(f'*x2)**{power}' for _ in range(99))
read = list(engine._core.parse(text, False, False))
calls = {
    'read depths': lambda: tuple(engine._core.nesting_depths(read)),
    'read_infix': lambda: engine.read_infix(text),
    'convert_expression': lambda: engine.convert_expression(read),
    'simplify': lambda: engine.simplify(text),
    'is_valid': lambda: engine.is_valid(text),
    'x1**2**63': lambda: engine.read_infix('x1**' + str(2 ** 63)),
}
out = {}
def run():
    for name, call in calls.items():
        try:
            out[name] = repr(call())
        except Exception as error:
            out[name] = f'{type(error).__name__}: {error}'[:200]
on_a_thread(int(sys.argv[1]), run)
print(json.dumps(out))
'''


def test_a_power_is_measured_as_the_conversion_writes_it() -> None:
    """On a table that declares `pow<N>`, the conversion writes `x1**2**62` as a chain of them, 62
    `pow2` on a table with no other: a text that reads 199 deep was written 6,238 deep, and needed
    1.99 MB of stack. Now the conversion measures what it writes and refuses past a limit before
    its tree grows deeper, on the guard's thread of 1.5 MiB, in a child process. An exponent of
    2**63 or more is written as the chain too (it came back as malformed prefix)."""
    done = subprocess.run([sys.executable, '-c', POWER_CHAIN_CHILD, str(1536 * 1024),
                           os.path.dirname(__file__)],
                          capture_output=True, text=True, timeout=600,
                          env={**os.environ, 'PYTHONWARNINGS': 'ignore'})
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out['read depths'] == '(199, 199)', out
    # the first chain past the limit is refused whole: 442 + 63 levels
    as_converted = 'ValueError: expression nested too deeply: as converted, its explicit depth is at least 505 '
    assert out['read_infix'].startswith(as_converted), out
    assert out['convert_expression'].startswith(as_converted), out
    assert out['simplify'].startswith(as_converted), out
    assert out['is_valid'] == 'False', out
    assert out['x1**2**63'] == repr(['pow2'] * 63 + ['x1']), out


@pytest.mark.skipif(not os.environ.get('SIMPLIPY_TEST_STACK_NEED'),
                    reason='a measurement, run where SIMPLIPY_TEST_STACK_NEED is set (the platform job)')
def test_the_stack_the_deepest_inputs_need(engine, tmp_path) -> None:
    """A REPORT, for the documentation's per-platform numbers: for each method, the smallest thread
    stack on which the deepest inputs run, to 16 KiB (64 KiB on Windows, whose stacks are reserved
    in that granularity), and its margin under 2,000,000 bytes. Printed (`-s`) and, on a CI runner,
    written to the job summary. It fails only where no thread up to 8 MiB runs a method; the guard
    above is the gate."""
    import platform
    from concurrent.futures import ThreadPoolExecutor
    inputs = worst_inputs(engine)
    step = 64 if sys.platform == 'win32' else 16
    floor = 64 if sys.platform == 'win32' else 32  # the smallest stack a thread is given

    def runs(method: str, kib: int) -> bool:
        return guard(tmp_path, inputs, [method], kib * 1024).returncode == 0

    def need(method: str) -> str | None:
        hi = 1536
        while not runs(method, hi):
            if hi == 8192:
                return None
            hi = min(2 * hi, 8192)
        if runs(method, floor):
            return f'at most {floor}'
        lo = floor
        while hi - lo > step:
            mid = (lo + hi) // 2 // step * step
            lo, hi = (lo, mid) if runs(method, mid) else (mid, hi)
        return str(hi)

    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    with ThreadPoolExecutor(cpus or 2) as pool:
        needs = dict(zip(GUARDED, pool.map(need, GUARDED)))

    def kib(value: str | None) -> int:
        return 10 ** 9 if value is None else int(value.split()[-1])

    where = f'{platform.system()} {platform.machine()}, Python {platform.python_version()}'
    lines = [f'Stack the deepest inputs need, {where}', '',
             '| method | need KiB (lower is better) | margin under 2,000,000 bytes (higher is better, '
             'must be above 1) |', '|---|---|---|']
    for method, value in sorted(needs.items(), key=lambda kv: -kib(kv[1])):
        margin = 'none' if value is None else f'{2_000_000 / (kib(value) * 1024):.2f}x'
        lines.append(f'| `{method}` | {"more than 8192" if value is None else value} | {margin} |')
    report = '\n'.join(lines)
    print('\n' + report)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as summary:
            summary.write(report + '\n\n')
    assert all(needs.values()), needs


# ------------------------------------------------------------------ as_code's single assignment

def nested_code(engine: SimpliPyEngine, tokens: list[str], variables: list[str]):
    """The code the nested rendering compiles to (`as_code` before single assignment)."""
    from simplipy.utils import codify
    prefix = engine._expand_defined(tokens)
    return codify(engine.prefix_to_infix(prefix, realization=True), variables)


def lined_code(engine: SimpliPyEngine, tokens: list[str], variables: list[str], height: int):
    from simplipy.utils import _codify_assignments
    prefix = engine._expand_defined(tokens)
    lines, result = engine._core.prefix_to_assignments(prefix, 'func', True, '_t', height)
    return _codify_assignments(lines, result, variables)


class _RecordingOperators:
    """`simplipy.operators`, recording each call it makes: the operator and its result's bytes."""

    def __init__(self, calls: list) -> None:
        self._calls = calls

    def __getattr__(self, name: str):
        import numpy as np
        import simplipy.operators
        real = getattr(simplipy.operators, name)

        def call(*args):
            out = real(*args)
            self._calls.append((name, np.asarray(out).tobytes()))
            return out
        return call


def run_recorded(code, args) -> tuple:
    """The value the code's function returns (its bytes) and the operations it runs, in order."""
    import types
    import numpy as np
    calls: list = []
    recording = types.SimpleNamespace(operators=_RecordingOperators(calls))
    fn = eval(code, {'simplipy': recording, 'numpy': np, 'np': np})
    value = np.asarray(fn(*args))
    return value.dtype.str, value.tobytes(), calls


@pytest.mark.parametrize('height', [2, 3, 5, 32])
def test_the_lines_run_the_nested_operations_in_the_nested_order(engine, height) -> None:
    # the same operations on the same operands, in the same order (Python evaluates arguments
    # left to right, and so do the lines), so the same value, bit for bit, and the same exception
    import numpy as np
    arity = {k: v for k, v in engine.operator_arity.items() if k not in engine.defined_functions}
    ops = [(k, v) for k, v in sorted(arity.items()) if v in (1, 2)]
    rng = random.Random(1217 + height)
    x = [np.array([0.0, -0.0, 1e308, -1.0, 0.5, np.inf, np.nan, 3.0]),
         np.array([0.0, 2.0, -1e308, 1e-310, -3.0, -np.inf, 1.0, 0.0]),
         np.array([-1.0, 0.0, 0.0, 5.0, 2.0, 1e300, -1e-300, np.nan])]
    lined_somewhere = 0
    for _ in range(200):
        tokens = random_tree(rng, rng.randint(2, 14), ops + [('/', 2), ('-', 2)] * 4,
                             [rng.randint(2, 60)])
        variables = ['x1', 'x2', 'x3']
        nested = run_recorded(nested_code(engine, tokens, variables), x)
        lined = run_recorded(lined_code(engine, tokens, variables, height), x)
        assert lined == nested, tokens
        lines, _ = engine._core.prefix_to_assignments(engine._expand_defined(tokens), 'func',
                                                      True, '_t', height)
        lined_somewhere += bool(lines) and len(nested[2]) > 2
    assert lined_somewhere > (20 if height < 32 else -1)


def test_an_operand_evaluated_first_becomes_a_line_first(engine) -> None:
    # the right operand of the top `-` reaches the line height, so the left operand, which
    # Python evaluates first, becomes a line ahead of it
    tokens = ['-', 'sin', 'x1'] + ['-', 'x1'] * 40 + ['x2']
    lines, result = engine._core.prefix_to_assignments(tokens, 'func', True, '_t', 32)
    names = [name for name, _ in lines]
    assert names[0] == '_t0' and lines[0][1].endswith('sin(x1)')
    assert names == sorted(names, key=lambda n: int(n[2:])) and len(names) == 2
    # no line and no result nests 32 levels
    for text in [rendering for _, rendering in lines] + [result]:
        depth = level = 0
        for ch in text:
            level += (ch == '(') - (ch == ')')
            depth = max(depth, level)
        assert depth < 32, text
