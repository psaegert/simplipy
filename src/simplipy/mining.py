"""Rule mining: discovering, certifying and checking an engine's rule files.

:class:`RuleMiner` holds the mining and certification methods. It is an ordinary
object over an engine, ``RuleMiner(engine).find_rules(...)``, and owns no state of its
own beyond the engine reference; ``SimpliPyEngine.find_rules`` and ``certify_rules``
are thin delegators to it. One mine runs per process: a module-level lock serializes
every mine and certify entry point, however many miners exist.

:func:`verify_mine` checks a mined file against the re-mine gates in its own mode, and
:func:`cross_mode_complexity` prices answers of different modes on one shared scale.
"""

import hashlib
import logging
import os
import re
import signal
import threading
import time
from typing import Callable, Collection, Iterator, NamedTuple, TYPE_CHECKING
from typing import Any
from copy import deepcopy

import numpy as np
import copy
import functools
import json

from simplipy.utils import (
    is_numeric_string,
    deduplicate_rules,
    dedup_target_wins,
    _dedup_keyed_rules,
    enumerate_expressions, count_expressions,
    remap_expression)

if TYPE_CHECKING:
    from .engine import Mode, SimpliPyEngine

# The miner is this module's
# power-user surface; the module helpers (_MINE_LOCK, ...) are private.
__all__ = ['CertifiedRule', 'RuleMiner', 'verify_mine', 'cross_mode_complexity']


class CertifiedRule(NamedTuple):
    """A rule :meth:`RuleMiner.certify_rules` certified: its ``source`` and ``target``, how
    (``certificate``: ``'minimal'``, no shorter target exists in the candidate library, or
    ``'verified'``, the hint was verified), the ``mode`` it was certified in and is licensed
    for, and what the judge's verdict rests on there (``basis``: ``'proved'``, an exact route
    proves it, or ``'evidence'``, it holds at every point the judge read)."""
    source: tuple[str, ...]
    target: tuple[str, ...]
    certificate: str
    mode: str
    basis: str


# THE ARTIFACT-AFFECTING SWITCH REGISTRY: every environment variable that can change a
# mined artifact, a certification verdict or a served answer. The core declares the list
# (`rust/env_switches.rs`, the constants its read sites use), so it cannot drift from what
# is read. The mine's provenance writer records every SET entry verbatim
# (`soundness.env_overrides`). The core reads its switches ONCE per process (at first
# use), so the record is faithful unless the caller mutates os.environ between first
# engine use and the mine.
try:
    from simplipy._core import ARTIFACT_ENV_SWITCHES as _CORE_ENV_SWITCHES  # type: ignore[attr-defined]
except ImportError:  # no extension: engine construction raises with the reason anyway
    _CORE_ENV_SWITCHES = []
ARTIFACT_ENV_SWITCHES: tuple[str, ...] = tuple(_CORE_ENV_SWITCHES)

_CONSTLIKE_LEAVES = {'<constant>', 'np.e', 'np.pi',
                     'float("inf")', 'float("-inf")', 'float("nan")'}

_MINE_LOCK = threading.Lock()

# A slot token is a SORT SIGIL plus an index (`?0` variable-leaf, `_0` subtree, `!0`
# certified subtree, `$0` certified-nonzero subtree). The promotion respells the sigil
# in place and never renumbers, so erasing it leaves an identity stable across sorts.
_SLOT_SIGIL = re.compile(r'^[_!?$](\d+)$')


def _rule_identity(lhs: Any, rhs: Any,
                   dummy_variables: list[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """One key for every spelling a rule wears between certification and the artifact.

    The proposal channel certifies CONCRETE variables (`x0`), :func:`deduplicate_rules`
    canonicalises them to the `?` sort, and the promotion pass then respells the sigil
    (`?0` -> `_0`/`!0`/`$0`). Tracking a certified pair through the post-mine stages
    needs an identity invariant under all three, so the variable canonicalisation runs
    first and the sort sigil is erased after it.
    """
    source, mapping = remap_expression(list(lhs), dummy_variables, variable_prefix='?')
    target, _ = remap_expression(list(rhs), dummy_variables, mapping, variable_prefix='?')
    return (tuple(_SLOT_SIGIL.sub(r'@\1', token) for token in source),
            tuple(_SLOT_SIGIL.sub(r'@\1', token) for token in target))


def _slots_to_variables(tokens: Any, dummy_variables: list[str]) -> tuple[str, ...]:
    """A rule side in the proposal channel's vocabulary: each slot (`?0`, `_1`, `!0`, `$2`)
    becomes the dummy variable of its index, the sort erased, as the channel certifies
    concrete variables and the promotion re-derives the sort. A slot beyond the dummy
    variables stays as it is, and the channel refuses it by its vocabulary."""
    out = []
    for token in tokens:
        match = _SLOT_SIGIL.match(str(token))
        index = int(match.group(1)) if match else None
        out.append(dummy_variables[index] if index is not None and index < len(dummy_variables)
                   else str(token))
    return tuple(out)


def _rules_sha256(rules: Any) -> str:
    """The sha256 of a rule file as a mine writes it (`json.dump(..., indent=4)`), so a pin
    taken from the rules in memory is the pin of the file's bytes."""
    text = json.dumps([[list(lhs), list(rhs)] for lhs, rhs in rules], indent=4)
    return hashlib.sha256(text.encode()).hexdigest()


def _finished_cell(path: str, key: str) -> list | None:
    """The rules of a cell this mine already finished, or ``None``: the file and its sidecar
    exist, the sidecar records a final, uninterrupted mine whose resume key is ``key`` (the
    checkpoint's fingerprint: parameters, mode, code, operators, data, numeric environment,
    universe, starting and other sets), and the file holds the bytes it recorded."""
    sidecar = path + '.provenance.json'
    if not (os.path.exists(path) and os.path.exists(sidecar)):
        return None
    try:
        with open(sidecar) as file:
            side = json.load(file)
        with open(path, 'rb') as file:
            raw = file.read()
    except (OSError, ValueError):
        return None
    progress = side.get('progress') or {}
    resume = side.get('resume') or {}
    if (progress.get('final') is not True or progress.get('interrupted')
            or resume.get('key') != key
            or resume.get('rules_sha256') != hashlib.sha256(raw).hexdigest()):
        return None
    return [(tuple(lhs), tuple(rhs)) for lhs, rhs in json.loads(raw)]


def _reconcile_proposal_census(
        outcomes: dict, trail: list, watch: dict, drops: dict,
        rules: Any, dummy_variables: list[str]) -> None:
    """Rewrite the proposal census so it describes the ARTIFACT, not the moment of
    certification.

    :meth:`RuleMiner._certify_proposals` records its verdicts BEFORE
    the covered-prune and the sort promotion have run, and every one of those stages may
    still drop a certified pair -- soundly. Left alone, the sidecar advertises rules the
    artifact does not contain: measured on the published ``acj-4-3-llm`` asset, 19 of the
    73 pairs it calls ``certified`` are absent from ``rules.json``.

    A dropped pair keeps its certification history (``stage``/``certificate``: it WAS
    certified) and gains the TERMINAL verdict ``certified_then_dropped`` naming the stage
    that removed it and that stage's own reason, so the drop is auditable rather than
    invisible. A certified pair that is neither present nor attributable is a hole in the
    provenance chain and raises: the sidecar must never be silently wrong.
    """
    present = {_rule_identity(lhs, rhs, dummy_variables) for lhs, rhs in rules}
    for identity, index in watch.items():
        if identity in present:
            continue
        record = drops.get(identity)
        if record is None:
            entry = trail[index]
            raise RuntimeError(
                f"certified proposal {entry['source']} -> {entry['target']} is absent from "
                f"the mined ruleset and no stage recorded dropping it -- the provenance "
                f"sidecar cannot account for one of its own certified pairs")
        stage, reason = record
        trail[index].update(verdict='certified_then_dropped',
                            dropped_at=stage, drop_reason=reason)
        outcomes['certified'] -= 1
        outcomes['certified_then_dropped'] += 1


def _in_parallel(fn: Callable, items: Any, prog: Any = None, name: str = '') -> Iterator:
    """``fn`` of each of ``items``, in order, on as many threads as the core's own pool
    (``_core.mine_threads``): for work that is one call into the core per item (which releases
    the interpreter) and reads nothing another item writes, so its results are the serial
    loop's. ``prog`` (a :class:`~simplipy.progress.Progress`) reports them as they come in,
    under ``name``."""
    from concurrent.futures import ThreadPoolExecutor
    from simplipy import _core  # type: ignore[attr-defined]
    items = list(items)
    workers = max(1, min(len(items), _core.mine_threads()))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(fn, items)
        yield from (results if prog is None else prog.track(results, name, total=len(items)))


def _tokens_in_vocabulary(tokens: Any, vocabulary: set) -> bool:
    """Vocabulary test for proposal/hint token sequences: numeric and constant-like
    literals are valid leaves everywhere (the generation-2 spellings carry their
    numbers as literal TOKENS -- `pow x0 2` where the retired ring spelled
    `pow2 x0` -- so a bare vocabulary-set test would silently skip every such
    proposal)."""
    return all(t in vocabulary or t in _CONSTLIKE_LEAVES or is_numeric_string(t)
               for t in tokens)


def _load_proposals(
        proposals: 'str | list | dict') -> tuple[list[tuple[tuple[str, ...], tuple[str, ...] | None]], dict]:
    """Load and normalize a :meth:`SimpliPyEngine.find_rules` proposal batch.

    Accepts a path to a proposals JSON file, or the equivalent in-memory object.
    TWO schemas are accepted (both reduce to a list of ``{source, target?}`` objects):

    (a) the consolidated artifact format -- a dict with key ``"proposals"`` whose
        entries are objects with ``"source"`` (a prefix token list) and an optional
        ``"target"`` (a prefix token list, used as the certification HINT); every
        other key (``why``, ``family``, ``tier``, ...) is ignored;
    (b) a bare list of such ``{source, target?}`` objects.

    Returns ``(entries, record)``: entries as ``(source_tuple, hint_tuple_or_None)``
    in FILE ORDER (the batch's processing order is the file's order -- part of the
    determinism contract), and the provenance record pinning WHAT was proposed:
    ``file`` (absolute path, or None for in-memory input) and ``sha256`` (of the raw
    file bytes, or of the normalized entries when no file exists -- the sidecar must
    pin the batch either way) plus ``count``. Malformed batches raise ``ValueError``
    HERE, before any mining compute is spent.
    """
    if isinstance(proposals, str):
        with open(proposals, 'rb') as file:
            raw = file.read()
        data = json.loads(raw)
        record: dict = {'file': os.path.abspath(proposals),
                        'sha256': hashlib.sha256(raw).hexdigest()}
    else:
        data = proposals
        record = {'file': None, 'sha256': None}
    if isinstance(data, dict):
        if 'proposals' not in data:
            raise ValueError("consolidated proposals object must carry a 'proposals' key")
        items = data['proposals']
    else:
        items = data
    if not isinstance(items, list):
        raise ValueError(f'proposals must be a list of {{source, target?}} objects, got {type(items).__name__}')
    entries: list[tuple[tuple[str, ...], tuple[str, ...] | None]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or 'source' not in item:
            raise ValueError(f'proposal {index}: expected an object with a "source" token list, got {item!r}')
        source = tuple(str(token) for token in item['source'])
        target = item.get('target')
        hint = tuple(str(token) for token in target) if target else None
        entries.append((source, hint))
    if record['sha256'] is None:
        normalized = json.dumps([[list(source), list(hint) if hint else None] for source, hint in entries])
        record['sha256'] = hashlib.sha256(normalized.encode()).hexdigest()
    record['count'] = len(entries)
    return entries, record


#: ONE MINE PER FILE: each file is mined in its own mode -- the mode's serve answer is the
#: mark, its canon reads the sources, its numerics accept -- in this order, so the
#: permissive mine reads the finished strict set as serving does. (rule mode, file key)
_MINE_MODES = (('default', 'strict'), ('permissive', 'permissive'))

#: The engine attribute holding each rule mode's own set.
_RULES_ATTR = {'default': 'simplification_rules',
               'permissive': 'permissive_simplification_rules'}

#: The judge loop gives up on ONE SOURCE (or proposal) when the acceptance has refused its pick
#: this many times. Each refusal strictly grows a finite exclusion set, so the loop terminates;
#: a cap that binds says the scan and the acceptance disagree about that source. The source
#: gets no rule and the mine goes on, and the incident is recorded (the sidecar's `given_up`,
#: one warning line) to be seen, not papered over. The cap is per source, so one source given
#: up on neither costs the others their rounds nor hides behind them.
_JUDGE_ROUNDS_MAX = 8

_LOG = logging.getLogger(__name__)


def _pick_pattern(source: Any, target: Any, dummy_variables: list[str]) -> tuple:
    """A pick as the rule the file would hold: its variables the slots `?<k>`, numbered over the
    source first."""
    p_src, mapping = remap_expression(list(source), dummy_variables=dummy_variables,
                                      variable_prefix='?')
    p_tgt, _ = remap_expression(list(target), dummy_variables, mapping, variable_prefix='?')
    return tuple(p_src), tuple(p_tgt)


def _given_up(incident: dict, provenance: dict | None) -> None:
    """Record an incident of the judge loop giving up on a source (``RuleMiner._judge_loop``,
    the proposal channel's loop): in the sidecar's ``given_up`` (carried by the checkpoint) and
    as one warning line. The source gets no rule; the mine goes on."""
    if provenance is not None:
        provenance.setdefault('given_up', []).append(incident)
    by: dict[str, int] = {}
    for refusal in incident['refused']:
        by[refusal['by']] = by.get(refusal['by'], 0) + 1
    _LOG.warning('simplipy mine: gave up on %s (%s, length %d, %s) after %d refusals (%s); it '
                 'gets no rule', ' '.join(incident['source']), incident['mode'],
                 incident['length'], incident['stage'], len(incident['refused']),
                 ', '.join(f'{name} {count}' for name, count in sorted(by.items())))


#: Batches below this size are judged in-process: spawning workers costs more than it saves.
_JUDGE_POOL_MIN = 64


#: The mine's judge watchdog (`find_rules`' `judge_warn_s`/`judge_fail_s`): a judgment past
#: the first is logged, one past the second fails the mine.
JUDGE_WARN_S = 60.0
JUDGE_FAIL_S = 600.0


class _JudgmentOverrun(BaseException):
    """Raised in the judging thread by the watchdog (`_watched_judgments`). A BaseException,
    so the sweep's per-rule ``except Exception`` cannot file it as a verdict."""


def _raise_in_thread(ident: int, exc: Any) -> None:
    """Raise ``exc`` in the thread ``ident`` at its next bytecode (``None`` withdraws one not
    yet raised): CPython's ``PyThreadState_SetAsyncExc``, which reaches any thread, the main
    one included, without a signal handler."""
    import ctypes
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(ident), ctypes.py_object(exc) if exc is not None else ctypes.c_void_p())


def _watched_judgments(pairs: list, warn_s: float = JUDGE_WARN_S,
                       fail_s: float = JUDGE_FAIL_S) -> list[dict]:
    """The contract judge's verdict record of each ``(lhs, rhs)`` pair, in order, judged one at
    a time with NO wall-clock timeout: a timeout would file a verdict the machine's load
    decided, and the mine memoises verdicts into its checkpoint. A WATCHDOG instead logs a
    judgment still running after ``warn_s`` seconds and fails the mine (``RuntimeError``,
    naming the rule) when one runs past ``fail_s``, by interrupting the judgment in the
    thread that runs it, whichever thread that is."""
    import contextlib
    import io
    import logging
    from . import _core
    from .verify import verify_ruleset
    log = logging.getLogger(__name__)
    judging = threading.get_ident()
    out: list[dict] = []
    for idx, (lhs, rhs) in enumerate(pairs):
        rule = f"{' '.join(lhs)} -> {' '.join(rhs)}"
        # `done` and `fired` change only under `lock`, so the watchdog interrupts a judgment
        # that is still running and never the code after it.
        lock = threading.Lock()
        done = threading.Event()
        fired = threading.Event()

        def _watch(rule: str = rule, lock: Any = lock, done: threading.Event = done,
                   fired: threading.Event = fired) -> None:
            if done.wait(warn_s):
                return
            log.warning('simplipy mine: the judgment of %s is still running after %g s',
                        rule, warn_s)
            if done.wait(max(fail_s - warn_s, 0.0)):
                return
            with lock:
                if not done.is_set():
                    fired.set()
                    _raise_in_thread(judging, _JudgmentOverrun)

        watchdog = threading.Thread(target=_watch, daemon=True)
        started = time.monotonic()
        before = _core.miss_counters()
        try:
            watchdog.start()
            try:
                # The sweep prints its CLI report; the mine's record is the sidecar.
                with contextlib.redirect_stdout(io.StringIO()):
                    report = verify_ruleset([[list(lhs), list(rhs)]], judge_timeout_s=0)
            finally:
                with lock:
                    done.set()
                watchdog.join()
            if fired.is_set():
                # Withdraw the watchdog's exception if it is still pending (it may arrive
                # right here instead, and the handler below takes either).
                _raise_in_thread(judging, None)
                raise _JudgmentOverrun
        except _JudgmentOverrun:
            raise RuntimeError(
                f'the judgment of {rule} ran past {fail_s:g} s (judge_fail_s); the mine '
                f'fails rather than file a verdict the clock decided') from None
        elapsed = time.monotonic() - started
        if elapsed > warn_s:
            log.warning('simplipy mine: the judgment of %s took %.1f s', rule, elapsed)
        misses = [now - then for now, then in zip(_core.miss_counters(), before)]
        _JUDGMENT_MISSES[(tuple(lhs), tuple(rhs))] = misses
        out.append(dict(report['detail'][0], idx=idx, misses=misses))
    return out


#: The fail-closed miss counters this process's judgments moved in other processes -- the
#: judge's pool workers, a split mine's shards (`_count_misses`). `_undecided` adds them to the
#: core's own, so a mine's record is a function of the mine, not of how many processes judged
#: it or where.
_MISSES_ELSEWHERE = [0, 0, 0, 0]

#: What each pair's judgment moved (`_watched_judgments`), wherever it ran: a shard hands it to
#: the merge with the tier it judged.
_JUDGMENT_MISSES: dict[tuple[tuple[str, ...], tuple[str, ...]], list[int]] = {}


def _count_misses(misses: Any) -> None:
    """Count what a judgment run in another process moved as this process's own
    (`_MISSES_ELSEWHERE`)."""
    for k, moved in enumerate(misses):
        _MISSES_ELSEWHERE[k] += int(moved)


def _judged(pairs: list, read: Callable, processes: int, warn_s: float,
            fail_s: float) -> list:
    """Each ``(lhs, rhs)`` pair's verdict record (`_watched_judgments`) as ``read`` reads it, in
    order: in this process for a small batch (fewer than ``_JUDGE_POOL_MIN`` pairs) or one
    process, else in a pool of ``processes`` spawned workers (the parent holds the core's
    threads). Rules are judged independently, so the answers are the same either way, and so
    are the miss counters: what a worker's judgments moved is counted here (`_count_misses`)."""
    pairs = [(list(lhs), list(rhs)) for lhs, rhs in pairs]
    if not pairs:
        return []
    if processes <= 1 or len(pairs) < _JUDGE_POOL_MIN:
        return [read(d) for d in _watched_judgments(pairs, warn_s, fail_s)]
    import multiprocessing
    # ONE PAIR PER TASK, to whichever worker is free: a judgment costs from milliseconds to
    # minutes, and the dear ones lie together (the pairs come in source order, one operator's
    # rules adjacent), so a contiguous chunk per worker left one worker judging the dear stretch
    # alone. `map` returns the parts in order, so the records and their order are unchanged.
    with multiprocessing.get_context('spawn').Pool(min(processes, len(pairs))) as pool:
        parts = pool.map(functools.partial(_judged_chunk, read=read, warn_s=warn_s,
                                           fail_s=fail_s), [[pair] for pair in pairs],
                         chunksize=1)
    out = []
    for (lhs, rhs), (value, misses) in zip(pairs, (x for part in parts for x in part)):
        _count_misses(misses)
        _JUDGMENT_MISSES[(tuple(lhs), tuple(rhs))] = misses
        out.append(value)
    return out


def _judged_chunk(pairs: list, read: Callable, warn_s: float, fail_s: float) -> list:
    """A pool worker's part of `_judged`: each record as ``read`` reads it, with what its
    judgment moved."""
    return [(read(d), d['misses']) for d in _watched_judgments(pairs, warn_s, fail_s)]


def _read_tier(detail: dict) -> str:
    from .verify import effective_tier
    return effective_tier(detail)


def _read_verdict(detail: dict) -> str | None:
    return detail.get('verdict')


def _read_basis(detail: dict, mode: str) -> str:
    return (detail.get('basis') or {}).get(mode, 'refused')


def judge_tiers(pairs: list, processes: int = 4, warn_s: float = JUDGE_WARN_S,
                fail_s: float = JUDGE_FAIL_S) -> list[str]:
    """THE JUDGE of the mine's per-length loop: the contract judge's effective tier of each
    ``(lhs, rhs)`` pair, in order, under the mine's watchdog (``warn_s``, ``fail_s``; see
    :func:`_watched_judgments`), on ``processes`` workers (`_judged`): the same tiers and the
    same miss counters however many."""
    return _judged(pairs, _read_tier, processes, warn_s, fail_s)


def judge_verdicts(pairs: list, processes: int = 4, warn_s: float = JUDGE_WARN_S,
                   fail_s: float = JUDGE_FAIL_S) -> list[str | None]:
    """The contract judge's verdict name of each ``(lhs, rhs)`` pair, in order (``CERTIFIED``,
    ``KILL``, ``NO-WITNESS``, ...): the reason beside :func:`judge_tiers`' tier, judged the
    same way."""
    return _judged(pairs, _read_verdict, processes, warn_s, fail_s)


def judge_bases(pairs: list, mode: str, processes: int = 4, warn_s: float = JUDGE_WARN_S,
                fail_s: float = JUDGE_FAIL_S) -> list[str]:
    """What the contract judge's verdict on each ``(lhs, rhs)`` pair rests on in ``mode``
    (``'strict'`` or ``'permissive'``), in order: ``'proved'`` (an exact route proves it there),
    ``'evidence'`` (it holds there on the judge's points alone) or ``'refused'``; judged as
    :func:`judge_tiers` judges. A mine records it per rule in its provenance sidecar."""
    return _judged(pairs, functools.partial(_read_basis, mode=mode), processes, warn_s, fail_s)


def _basis_record(bases: list[str]) -> dict:
    """The sidecar's record of a file's bases: the count of each and the basis of every rule,
    in the file's order."""
    return {**{b: bases.count(b) for b in ('proved', 'evidence', 'refused')}, 'rules': bases}


def _file_mode(rule_mode: str) -> str:
    return dict(_MINE_MODES)[rule_mode]


def _mine_modes(modes: Any) -> set:
    """The rule modes a mine runs, from ``find_rules(modes=...)``: mode names (``strict``,
    ``permissive``, or :class:`~simplipy.Mode` members), both when ``None``."""
    if modes is None:
        return {rule_mode for rule_mode, _ in _MINE_MODES}
    from .engine import _coerce_rule_mode
    names = [modes] if isinstance(modes, str) else list(modes)
    if not names:
        raise ValueError(f'modes must name strict or permissive, got {modes!r}')
    return {_coerce_rule_mode(name) for name in names}


def _mode_tiers(rule_mode: str) -> frozenset:
    """The judged tiers a rule mode's file may hold (`verify.MODE_TIERS`, the one table)."""
    from .verify import MODE_TIERS
    return MODE_TIERS[_file_mode(rule_mode)]


def _twin_shadow_owners(census: list) -> set[int]:
    """The rows TWIN-SHADOW REMOVAL drops, read off a shadow census: the owner of each
    ``(victim, owner, False, 'twin-shadow')`` entry whose victim stays -- the victim's own
    orientation twin carries the owner's canonical rewrite, so with the owner gone it mints
    in its place and the served set is unchanged. Lowest rows first, so of a mutual pair
    the earlier row stays."""
    gone: set[int] = set()
    for victim, owner, owner_was_twin, kind in sorted(census):
        if kind == 'twin-shadow' and not owner_was_twin and victim != owner and victim not in gone:
            gone.add(owner)
    return gone


#: `SIMPLIPY_*` variables that change no artifact: the diagnostics (`*_TRACE`), the
#: test-asset, test-torch and test-speed switches, the build stamp, the progress cadence and
#: the trusted-module list.
_INERT_ENV = ('SIMPLIPY_TEST_REQUIRE_ASSETS', 'SIMPLIPY_TEST_REQUIRE_TORCH', 'SIMPLIPY_TEST_SPEED',
              'SIMPLIPY_BUILD', 'SIMPLIPY_MINE_PROGRESS_INTERVAL', 'SIMPLIPY_TRUSTED_MODULES')


def env_overrides(environ: Any = None) -> dict[str, str]:
    """Every ``SIMPLIPY_*`` variable set in ``environ`` (default: this process) that is not
    inert: the declared switches (:data:`ARTIFACT_ENV_SWITCHES`, empty since 0.15) and any
    other, so a switch a later build reads, or a stale one, is recorded rather than assumed
    harmless. A mine records it in its sidecar; ``simplipy verify-mine`` requires it empty."""
    environ = os.environ if environ is None else environ
    return {key: value for key, value in sorted(environ.items())
            if key.startswith('SIMPLIPY_') and not key.endswith('_TRACE')
            and key not in _INERT_ENV}


def code_digest() -> dict[str, str]:
    """The code a mine runs: the sha256 of the compiled core and of the package's Python
    sources. A checkpoint resumes only under the digest it was written with."""
    import simplipy
    from simplipy import _core
    root = os.path.dirname(os.path.abspath(simplipy.__file__))
    python = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            if name.endswith('.py'):
                path = os.path.join(dirpath, name)
                python.update(os.path.relpath(path, root).encode())
                with open(path, 'rb') as file:
                    python.update(file.read())
    with open(_core.__file__, 'rb') as file:
        core = hashlib.sha256(file.read()).hexdigest()
    return {'core': core, 'python': python.hexdigest()}


def _near_miss_frac() -> float:
    """The high-precision re-judgement's near-miss gate, as the core declares it."""
    from simplipy import _core
    return float(_core.NEAR_MISS_FRAC)


def _judge_digest() -> str:
    """The sha256 of the contract judge's source (`verify/_contract.py`)."""
    from .verify import _contract
    with open(_contract.__file__, 'rb') as file:
        return hashlib.sha256(file.read()).hexdigest()


#: Slot sigils. A pattern carrying one matches many instances, and the constructor may
#: reach the endpoint on the PATTERN while refusing it on some of them.
_SLOT_SIGILS = ('_', '?', '!', '$', '<')


def _mode_paths(out_path: str) -> dict[str, str]:
    """The files a mine writes, one per mode, derived from the requested output path.

    The strict set takes the path exactly as passed. The sibling replaces the mode
    marker rather than append to it: a trailing ``_strict`` on the stem is stripped
    first, so ``rules_strict.json`` (the naming convention of 0.15) yields
    ``rules_permissive.json``. Markerless names get the same sibling.
    """
    base, ext = os.path.splitext(out_path)
    if base.endswith('_strict'):
        base = base[:-len('_strict')]
    return {'strict': out_path, 'permissive': f'{base}_permissive{ext}'}


def _is_ground(tokens: Any) -> bool:
    """No slots and no `<constant>`: the pattern IS its only instance."""
    return not any(str(t).startswith(_SLOT_SIGILS) for t in tokens)


def _preempted_by(engine: Any, lhs: Any, rhs: Any, mode: str) -> bool:
    """THE PREEMPTION GATE: does `mode`'s CONSTRUCTOR already reach this rule's endpoint
    without the rule? `_finalize` drops such a rule from the mode's file and lists it in the
    sidecar (``gates.preempted``); the expected count is 0, because the miner's mark is the
    mode's serve answer, which contains the constructor.

    Asked with the engine's own simplifier in that mode, against a RULE-LESS twin, so the
    answer is "the constructor does this" and never "some other rule does this" -- the
    second would make the prune order-dependent, dropping whichever of two mutually
    covering rules happened to be tested first.

    Compared on SIMPLIFIED sides, not on tokens. `1e-08` and `0.00000001` are the same
    number, and an earlier version of this comparison read them as different and reported
    17 preempted where the truth was 29.
    """
    # Cached ON THE ENGINE, not in a dict keyed by `id()`. CPython reuses an id once the
    # object behind it is collected, so an id-keyed cache can hand a fresh engine a twin
    # built from a DIFFERENT operator table -- which is exactly what happened, and the
    # prune then silently answered "not preempted" for everything.
    # GROUND RULES ONLY, and this is a correctness bound rather than caution. Asking the
    # constructor about a PATTERN answers a question about the pattern, not about the
    # instances the rule matches, and the two genuinely differ: in permissive the constructor
    # takes `/ $0 $0` to `1` -- the slot carries a nonzero-a.e. certificate -- while
    # taking the instance `inf / inf` to `nan`. Pruning on the pattern would delete
    # `/ $0 $0 -> 1` for an answer about the pattern, not about the rule's instances.
    #
    # For a GROUND rule the pattern IS its only instance, so the question the constructor
    # answers is the question asked. That still retires what the prune was for: the
    # 18-rule `f(+-10^-k) -> +-10^-k` family is ground, and so is every literal
    # evaluation folding now performs.
    if not (_is_ground(lhs) and _is_ground(rhs)):
        return False
    bare = getattr(engine, '_ruleless_twin', None)
    if bare is None:
        from .engine import SimpliPyEngine
        bare = SimpliPyEngine(operators=engine._operators_config, rules=[])
        engine._ruleless_twin = bare
    # No error is read as "not preempted": a ground rule side the engine cannot read is a
    # defect of the rule set, and the gate reports it by raising instead of keeping the rule.
    from .engine import UNBOUNDED
    return tuple(bare.simplify(list(lhs), mode=mode, effort=UNBOUNDED)) == \
        tuple(bare.simplify(list(rhs), mode=mode, effort=UNBOUNDED))


def _dead_rules(engine: Any, rule_mode: str, rules: Any) -> list:
    """THE LIVENESS GATE: the rows of ``rules`` that the engine holding them does not serve.

    A shipped rule is live when, on every generic instance of its left side (each slot a
    fresh variable, each wide slot also a composite: the covered-rule prune's variants without
    its non-finite tier, ``engine._coverage_variants``), the mode's serve answer reaches its
    right side's
    instance or something below it (``engine._reaches_promise``). A rule that misses is dead
    or shadowed: another rule takes its instance first and ends dearer, so the row ships and
    never decides an answer. Expected empty.
    -> ``[lhs, rhs, instance, answer]`` per dead row (the first instance it misses on).
    """
    from .engine import _coverage_variants, _reaches_promise
    core = engine._core
    arity = engine._effective_arity
    dead: list = []
    for lhs, rhs in rules:
        for variant_lhs, variant_rhs in _coverage_variants(tuple(lhs), tuple(rhs), rule_mode,
                                                           non_finite=False):
            if not _reaches_promise(core, rule_mode, variant_lhs, variant_rhs, arity):
                dead.append([list(lhs), list(rhs), variant_lhs,
                             list(core.mine_mark(variant_lhs, rule_mode=rule_mode))])
                break
    return dead


def _permissive_reading(engine: Any, source: tuple[str, ...],
                        target: tuple[str, ...]) -> tuple[str, ...]:
    """Permissive's canonical form of an offered strict rule's left side ``source``: the state
    permissive's walk starts from (its parse and canon, no pass), where its rules are first
    tried. Permissive reads a ground pole as its infinity there (`atan2(C, atanh(-1))` is
    `atan2(C, -inf)`), while the load reads a rule's spelling without that fold, so a strict rule
    spelled with the pole would never match; adopted at the walk's reading, it fires.

    The spelling stays where nothing needs adopting: where the load reads the spelling as it
    reads the walk's state (the rule fires as written), where that state already costs no more
    than ``target`` in permissive's price (permissive's own reading covers the rule:
    `tan(atan(sin(x)))` reads as `sin(x)`), and where the reading is atomic or unreadable. The
    lane then reads the rule as covered, or refuses it. Whether an adopted rule holds is the
    acceptance's question, as for any proposal: it holds in permissive, or strict holds it at that
    form."""
    core = engine._core
    try:
        reading = core.ac_simplify_in_mode(list(source), 0, 'explicit', 0, rule_mode='permissive')
        # None: the reading is past a nesting limit, where simplify answers the source itself
        reading = [str(t) for t in (source if reading is None else reading)]
        if len(reading) <= 1 or (core.mine_sources([list(source)], rule_mode='permissive')
                                 == core.mine_sources([reading], rule_mode='permissive')):
            return tuple(source)
        covered = (core.ac_complexity_certified(reading, 'mode', rule_mode='permissive')
                   <= core.ac_complexity_certified(list(target), 'mode', rule_mode='permissive'))
    except ValueError:
        return tuple(source)
    return tuple(source) if covered else tuple(reading)


def _uncovered_strict_rules(engine: Any, strict_rules: Any) -> list:
    """THE COVERAGE GATE: permissive includes strict, so the permissive file covers the strict file.
    On each strict rule's generic instance (each slot a fresh variable, ``<constant>`` kept), the
    serve answer of permissive (the engine holding the permissive file) must cost no more, in
    permissive's price (its certified complexity, what its simplify descends), than the rule's
    right side there. Permissive's ordering and liveness are its own, so the rule itself need not
    be in the file: an answer at least as cheap covers it. A rule of the tier ``strict`` is owed
    nothing: its float64 truth rests on a division by an exact zero, which permissive reads as no
    value (``-0.1*log(x) -> log(rootn(x, -10))``, +inf against no value at x = 0); it is judged
    only where its instance is not covered otherwise. Expected empty.
    -> ``[lhs, rhs, instance, answer]`` per strict rule not covered (an answer or a side permissive
    cannot price is not covered)."""
    from .engine import _coverage_variants
    from .verify import _judgment, effective_tier
    core = engine._core
    uncovered: list = []
    for lhs, rhs in strict_rules:
        (instance, promise), = _coverage_variants(tuple(lhs), tuple(rhs), 'permissive',
                                                  non_finite=False, composite=False)
        try:
            answer = list(core.mine_mark(list(instance), rule_mode='permissive'))
            cost = core.ac_complexity_certified(answer, 'mode', rule_mode='permissive')
            bar = core.ac_complexity_certified(list(promise), 'mode', rule_mode='permissive')
        except ValueError:
            answer, cost, bar = None, 1, 0
        if cost > bar and effective_tier(_judgment(list(lhs), list(rhs))) != 'strict':
            uncovered.append([list(lhs), list(rhs), list(instance), answer])
    return uncovered


def _rule_gates(engine: Any, rule_mode: str, rules: Any) -> dict[str, list]:
    """The load's gates on the rules the mode holds, installed in ``engine``: ``twin_shadow``
    (rows the load would mint anyway), ``engine_owned_law`` (a respelling within one canonical
    state, or an instance of a law the search applies) and ``translation`` (what the mode's load
    subsumes or drops). Each lists what breaks it; read by the mine's finalization and by
    :func:`verify_mine`."""
    core = engine._core
    rules = [(tuple(lhs), tuple(rhs)) for lhs, rhs in rules]
    _, subsumed, dropped, _ = core.ac_rules_info_in_mode(rule_mode=rule_mode)
    return {
        'twin_shadow': [[list(rules[owner][0]), list(rules[owner][1])] for owner in sorted(
            _twin_shadow_owners(core.ac_shadow_census(rule_mode=rule_mode)))],
        'engine_owned_law': [
            [list(lhs), list(rhs), law] for lhs, rhs in rules
            if (law := core.law_instance(list(lhs), list(rhs), rule_mode=rule_mode)) is not None],
        'translation': ([{'subsumed': subsumed, 'dropped': dropped}]
                        if subsumed or dropped else []),
    }


#: A safety cap on the rounds of overlap completion: the pass runs to its fixpoint (a round that
#: offers nothing new or certifies nothing), which the cell bounds; the cap only stops a defect.
_COMPLETION_ROUNDS = 32


def _term(tokens: Any, arity: dict, side: str) -> Any:
    """A rule side as a term: ``(token, *children)`` for an operator or a leaf, and
    ``('#var', side, slot)`` for a slot, ``side`` keeping two rules' slots apart."""
    def go(i: int) -> tuple[Any, int]:
        token = str(tokens[i])
        if _SLOT_SIGIL.match(token):
            return ('#var', side, token), i + 1
        children, j = [], i + 1
        for _ in range(arity.get(token, 0)):
            child, j = go(j)
            children.append(child)
        return (token, *children), j
    return go(0)[0]


def _resolve(term: Any, subst: dict) -> Any:
    """``term`` under the substitution, every bound variable replaced throughout."""
    while term[0] == '#var' and term in subst:
        term = subst[term]
    if term[0] == '#var':
        return term
    return (term[0], *(_resolve(child, subst) for child in term[1:]))


def _unify(a: Any, b: Any, subst: dict) -> dict | None:
    """Syntactic unification (occurs check included) of two terms under ``subst``."""
    while a[0] == '#var' and a in subst:
        a = subst[a]
    while b[0] == '#var' and b in subst:
        b = subst[b]
    if a == b:
        return subst
    if b[0] == '#var' and a[0] != '#var':
        a, b = b, a
    if a[0] == '#var':
        if a in _term_variables(_resolve(b, subst)):
            return None
        return {**subst, a: b}
    if a[0] != b[0] or len(a) != len(b):
        return None
    for x, y in zip(a[1:], b[1:]):
        found = _unify(x, y, subst)
        if found is None:
            return None
        subst = found
    return subst


def _term_variables(term: Any) -> list:
    if term[0] == '#var':
        return [term]
    return [v for child in term[1:] for v in _term_variables(child)]


def _subterms(term: Any, path: tuple = ()) -> list:
    """Every (path, subterm) of ``term`` that is not a variable, the root first."""
    if term[0] == '#var':
        return []
    out = [(path, term)]
    for k, child in enumerate(term[1:]):
        out += _subterms(child, path + (k,))
    return out


def _tokens(term: Any, names: dict) -> list[str]:
    """A term in prefix tokens, each variable spelled by ``names`` (filled in order of first
    appearance as ``x0``, ``x1``, ...)."""
    if term[0] == '#var':
        if term not in names:
            names[term] = f'x{len(names)}'
        return [names[term]]
    return [term[0]] + [t for child in term[1:] for t in _tokens(child, names)]


def _critical_instances(rules: Any, arity: dict) -> list[tuple[int, list[str], list[str]]]:
    """The instances on which two rules OVERLAP, as ``(row, instance, rhs_instance)``: the left
    side of row ``i`` under the most general unifier of one of its non-variable subterms with
    another rule's left side (the critical pairs of completion), the root included where the
    two rows differ. A `?` slot binds a variable leaf only, so a unifier binding one to a
    composite is no instance. Unification is syntactic, on the written prefix form; an
    overlap only the AC matcher sees (inside a sum or product bag) is not found here."""
    terms = [(_term(lhs, arity, 'a'), _term(rhs, arity, 'a')) for lhs, rhs in rules]
    others = [_term(lhs, arity, 'b') for lhs, _ in rules]
    by_head: dict = {}
    for j, term in enumerate(others):
        by_head.setdefault(term[0], []).append(j)
    out, seen = [], set()
    for i, (lhs, rhs) in enumerate(terms):
        for path, sub in _subterms(lhs):
            for j in by_head.get(sub[0], []):
                if j == i and not path:
                    continue
                subst = _unify(sub, others[j], {})
                if subst is None:
                    continue
                if any(v[2].startswith('?') and _resolve(v, subst)[0] != '#var'
                       for v in set(_term_variables(lhs)) | set(_term_variables(others[j]))):
                    continue
                names: dict = {}
                instance = _tokens(_resolve(lhs, subst), names)
                rhs_instance = _tokens(_resolve(rhs, subst), names)
                key = (i, tuple(instance))
                if key not in seen:
                    seen.add(key)
                    out.append((i, instance, rhs_instance))
    return out


def _unjoined_overlaps(engine: Any, rule_mode: str, rules: Any, prog: Any = None) -> list[dict]:
    """THE OVERLAPS THAT DO NOT JOIN: where two rules overlap at an instance of row ``i``'s left
    side (a critical instance, ``_critical_instances``, or the row's own generic instance,
    each slot a variable), the engine's answer on the instance with the row
    suppressed (the other path, ``A``) is taken by the engine holding the file to a state other
    than its answer on the row's right side (``B``). Each is listed with the rule completion
    would add between the two, the dearer state to the cheaper one in the serve ordering:
    ``{rule, instance, other_path, rhs_path, completion}``, once per completion. An instance
    no other path moves (``A`` is the rule-less answer) is no overlap. ``prog`` (a
    :class:`~simplipy.progress.Progress`) reports the instances as they are read."""
    from .engine import _UNBOUNDED_WIRE, _coverage_variants
    core = engine._core
    rules = [(tuple(lhs), tuple(rhs)) for lhs, rhs in rules]
    arity = engine._effective_arity
    every_row = list(range(len(rules)))
    instances = _critical_instances(rules, arity)
    for i, (lhs, rhs) in enumerate(rules):
        instances += [(i, list(vl), list(vr)) for vl, vr in _coverage_variants(
            lhs, rhs, rule_mode, non_finite=False, composite=False)]
    out, seen, done = [], set(), set()
    for i, instance, rhs_instance in (instances if prog is None
                                      else prog.track(instances, 'overlap instances')):
        if (i, tuple(instance)) in seen:
            continue
        seen.add((i, tuple(instance)))
        other = core.ac_simplify_suppressed(list(instance), 48, 'explicit', _UNBOUNDED_WIRE, [i],
                                            rule_mode=rule_mode)
        bare = core.ac_simplify_suppressed(list(instance), 48, 'explicit', _UNBOUNDED_WIRE, every_row,
                                           rule_mode=rule_mode)
        # None: the answer is past a nesting limit, where simplify answers the instance itself
        other, bare = (list(instance) if x is None else x for x in (other, bare))
        if other == bare:
            continue
        a = list(core.mine_mark(list(other), rule_mode=rule_mode))
        b = list(core.mine_mark(list(rhs_instance), rule_mode=rule_mode))
        if a == b:
            continue
        completion = ((a, b) if core.ac_ordered_below_in(b, a, rule_mode=rule_mode)
                      else (b, a))
        if (tuple(completion[0]), tuple(completion[1])) in done:
            continue  # one completion joins every overlap it is listed for
        done.add((tuple(completion[0]), tuple(completion[1])))
        out.append({'rule': [list(rules[i][0]), list(rules[i][1])], 'instance': list(instance),
                    'other_path': a, 'rhs_path': b,
                    'completion': [list(completion[0]), list(completion[1])]})
    return out


def _operator_max_length(setting: Any, operators: Any) -> dict[str, int]:
    """THE PER-LENGTH OPERATOR SET of a mine, normalized: ``{operator: n}`` keeps ``operator``
    out of every source and candidate longer than ``n`` tokens; an operator it does not name
    appears at every length (``None`` and ``{}`` name none), and one bounded at 0 at none: the
    engine supports it, and the mine does not mine it (``_unmined``). Each key must be one of
    ``operators`` and each bound a non-negative integer. Sorted by operator, as the sidecar's
    parameters and the checkpoint's key record it."""
    if setting is None:
        return {}
    if not isinstance(setting, dict):
        raise ValueError(f'operator_max_length must map operators to lengths, '
                         f'got {type(setting).__name__}')
    unknown = sorted(str(op) for op in setting if op not in operators)
    if unknown:
        raise ValueError(f'operator_max_length names operators the engine does not have: '
                         f'{", ".join(unknown)}')
    for op, bound in setting.items():
        if isinstance(bound, bool) or not isinstance(bound, int) or bound < 0:
            raise ValueError(f'operator_max_length[{op!r}] must be a non-negative integer, '
                             f'got {bound!r}')
    return {str(op): int(setting[op]) for op in sorted(setting)}


def _unmined(operator_max_length: dict | None) -> set[str]:
    """THE OPERATORS A MINE SUPPORTS AND DOES NOT MINE: those its per-length operator set bounds
    at 0 (``_operator_max_length``). They appear in no source and no candidate, so no rule of the
    mine mentions one: not a proposal (its vocabulary leaves them out), not a completion (the cell
    holds none), and verify-mine checks the file (``unmined``). A positive bound below an
    operator's shortest expression (1 for a unary one, 2 for a binary one) keeps it out of the
    sources and candidates too, but not out of the proposals' vocabulary: a mine bounds an operator
    so to keep it out of the scan while a proposal may still use it (test_candidate_class)."""
    return {op for op, bound in (operator_max_length or {}).items() if bound == 0}


def _operators_digest(operators: dict) -> str:
    """The sha256 of an operator table as a mine reads it (every key of every spec, ``family``
    and ``slow`` included), in a canonical JSON spelling: a sidecar records it, and verify-mine
    compares the table it is given with it."""
    return hashlib.sha256(json.dumps(operators, sort_keys=True, default=str).encode()).hexdigest()


def _excluded_at_length(length: int, operator_max_length: dict | None) -> set[str]:
    """The operators an expression of ``length`` tokens may not hold under the mine's
    per-length operator set (``_operator_max_length``): those bounded below ``length``. The
    one reading of the setting: the universe (``_universe``) and the cell test (``_in_cell``)
    both ask it."""
    return {op for op, bound in (operator_max_length or {}).items() if bound < length}


_Universe = tuple[dict[int, set[tuple[str, ...]]], dict[int, int]]


def _universe(leaf_nodes: list[str], non_leaf_nodes: dict[str, int], max_length: int,
              operator_max_length: dict | None = None) -> _Universe:
    """THE MINE'S UNIVERSE, its sources and its candidates alike: every expression of
    ``1..max_length`` tokens over ``leaf_nodes`` and the operators ``non_leaf_nodes``, each
    operator only in expressions as long as the per-length operator set allows
    (``_excluded_at_length``). Lengths that allow the same operators are enumerated together,
    completely and bottom-up (:func:`~simplipy.utils.enumerate_expressions`), and every length is
    checked against the counting recurrence over the same operators
    (:func:`~simplipy.utils.count_expressions`): two paths, one truth.
    -> ``(expressions_of_length, counts)``."""
    groups: list[tuple[dict[str, int], list[int]]] = []
    for length in range(1, max_length + 1):
        excluded = _excluded_at_length(length, operator_max_length)
        allowed = {op: arity for op, arity in non_leaf_nodes.items() if op not in excluded}
        if groups and groups[-1][0] == allowed:
            groups[-1][1].append(length)
        else:
            groups.append((allowed, [length]))
    expressions: dict[int, set[tuple[str, ...]]] = {}
    counts: dict[int, int] = {}
    for allowed, lengths in groups:
        group_counts = count_expressions(len(leaf_nodes), allowed, lengths[-1])
        enumerated = enumerate_expressions(leaf_nodes, allowed, lengths[-1])
        for length in lengths:
            if len(enumerated[length]) != group_counts[length]:
                raise AssertionError(
                    f'enumeration incomplete at length {length}: '
                    f'{len(enumerated[length]):,} != {group_counts[length]:,}')
            expressions[length] = enumerated[length]
            counts[length] = group_counts[length]
    return expressions, counts


def _in_cell(overlap: dict, max_source: int | None,
             operator_max_length: dict | None = None,
             literals: Collection[str] | None = None) -> bool:
    """Is the overlap's completion a rule of the mine's cell: its source a source of the
    mine's universe, no longer than the mine's sources (``max_source``, None for no bound),
    holding no operator the per-length operator set (``operator_max_length``) keeps out of its
    length, and no literal but the universe's own (``literals``, :func:`_cell_literals`; None
    for no bound)? A source outside the universe is one the mine does not enumerate, and
    completing there breeds without end: each completion overlaps the rules again at a longer
    instance. The canon writes a fully numeric part of that instance as one literal, so a
    source no longer than the mine's can still lie outside it: `floor(1 + (10 - x0))` is
    `floor(11 - x0)`, four tokens and a number the mine never enumerates, and its completion
    overlaps the rules again on further numbers."""
    source = overlap['completion'][0]
    if max_source is not None and len(source) > max_source:
        return False
    excluded = _excluded_at_length(len(source), operator_max_length)
    if any(str(token) in excluded for token in source):
        return False
    return literals is None or all(str(token) in literals for token in source
                                   if _is_literal(str(token)))


def _is_literal(token: str) -> bool:
    """Is ``token`` a literal leaf: a numeral of the engine's grammar or a constant-like leaf
    (`np.pi`, `float("inf")`, `<constant>`)?"""
    return token in _CONSTLIKE_LEAVES or is_numeric_string(token)


def _cell_literals(engine: Any, leaf_nodes: Any, rule_mode: str) -> frozenset[str]:
    """THE LITERALS OF THE MINE'S CELL: each literal among the universe's leaves
    (``_universe``'s ``leaf_nodes``) as the mode's sources write it (`(-10)` is `-10`), which
    the cell test (:func:`_in_cell`) holds a completion's source to."""
    core = engine._core
    return frozenset(token for leaf in leaf_nodes
                     for token in core.mine_mark([str(leaf)], rule_mode=rule_mode)
                     if _is_literal(token))


def _completion_pattern(overlap: dict) -> tuple:
    """An overlap's completion as the rule a file would hold: its variables the slots `?<k>`."""
    src, tgt = overlap['completion']
    names = [t for t in dict.fromkeys(list(src) + list(tgt)) if re.fullmatch(r'x\d+', t)]
    both, _ = remap_expression(list(src) + list(tgt), names, variable_prefix='?')
    return tuple(both[:len(src)]), tuple(both[len(src):])


def _licences(engine: Any, rule_mode: str, pairs: list, judge: Callable,
              judged: dict | None = None, max_source: int | None = None,
              operator_max_length: dict | None = None,
              literals: Collection[str] | None = None) -> dict:
    """``verify.licensed`` of each distinct pair in the file of ``rule_mode``: the judge's tier
    holds in the mode and no named policy refuses it (evidence, the constant count, ground
    composites, the cell, the ordering, the specials, duplication, what the engine does
    itself, well-formedness), each policy read from its one place. ``judged`` memoises the
    judge's tier by pair. -> ``{pair: {'licensed', 'holds', 'tier', 'refused_by'}}``."""
    from .verify import licensed
    judged = {} if judged is None else judged
    distinct = list(dict.fromkeys(pairs))
    new = [pair for pair in distinct if pair not in judged]
    for pair, tier in zip(new, judge(new) if new else []):
        judged[pair] = tier
    mode = _file_mode(rule_mode)
    return {pair: licensed(list(pair[0]), list(pair[1]), mode, engine, max_source=max_source,
                           operator_max_length=operator_max_length, literals=literals,
                           detail={'tier': judged[pair]})
            for pair in distinct}


def _prefilter_reading(engine: Any, X: Any, var_names: Any, rtol: float,
                       atol: float) -> Callable:
    """THE strict MINT'S ROW AGREEMENT on the mine's rows `X` (its sample and confirmation rows),
    as the overlap gate reads it (``_core.prefilter_agrees``, the scan's own reading): a
    function of a completion ``[lhs, rhs]`` (the mine's variables) -> True, False, or None for a
    completion holding a ``<constant>``, which a fit decides."""
    X = np.asarray(X, dtype=np.float64)
    flat, n = X.flatten(order='C').tolist(), X.shape[0]
    names = list(var_names)
    return lambda completion: engine._core.prefilter_agrees(
        list(completion[0]), list(completion[1]), names, flat, n, rtol=rtol, atol=atol)


def _undecided_reading(engine: Any, var_names: Any, node_budget: int | None = None) -> Callable:
    """THE MINT'S UNDECIDED SOURCE (an undecided check fails closed), as the overlap gate reads it
    (``_core.mint_undecided``: the predicate the mint's scan reads, ``worker::variable_free_reading``,
    under the mine's scan budget ``node_budget``): a function of a completion ``[lhs, rhs]`` (the
    mine's variables ``var_names``) -> True where the mint refuses its source as one it cannot
    decide, a variable-free source holding a head the interval layer cannot enclose
    (`besselj(<constant>, acos(0))`). The mint mints no such completion in either mode, and counts
    the refusal as undecided; the gate lists it as undecided, never as missing."""
    names = list(var_names)
    return lambda completion: engine._core.mint_undecided(
        list(completion[0]), names, node_budget=node_budget)


def _overlap_gate(engine: Any, rule_mode: str, rules: Any, judge: Callable,
                  verdicts: Callable | None = None, max_source: int | None = None,
                  prog: Any = None,
                  operator_max_length: dict | None = None,
                  prefilter: Callable | None = None,
                  literals: Collection[str] | None = None,
                  undecided: Callable | None = None) -> tuple[list, list, list, list, list]:
    """THE OVERLAP GATE: every overlap that does not join (``_unjoined_overlaps``) within the
    mine's cell (``_in_cell``: ``max_source``, ``operator_max_length``, ``literals``) is asked
    about as the rule completion would add its completion, and the completion is demanded exactly
    where the completion step would add it. Where a named reason says why the step would not, the
    overlap is listed under that name; only a completion missing for no named reason fails.
    In the completion step's order:

    - ``refused``: ``verify.licensed`` refuses the completion in the mode -- the judge's tier
      (with ``verdicts``, ``judge_verdicts``, the judge's verdict where the tier does not hold) or
      the named policies (``refused_by``);
    - ``undecided``: licensed, and the mint refuses its source as one it cannot decide
      (``undecided``, ``_undecided_reading``; failing closed, a variable-free source holding a
      head the interval layer cannot enclose is not scanned, in either mode). `besselj(<constant>,
      acos(0)) -> <constant>` holds, and the judge proves it, but the layer encloses `besselj`
      with a free order in neither reading;
    - ``prefiltered``: licensed, and in strict the mint's row agreement refuses it on the mine's
      rows (``prefilter``, ``_prefilter_reading``: the prefilter stays, and strict has
      no high-precision rescue, so an identity whose rounding a function magnifies past it is no
      rule the strict file holds, and stays permissive's, whose file joins it:
      `abs(atan(sinh(x0))) -> acos(1/cosh(x0))`, 3.80e-8 against 3.94e-8 at x0 = 17.8);
    - ``refused`` again: licensed, and the mine's acceptance refuses it (``RuleMiner._refusals``,
      the one acceptance of picks, proposals and completions, with the file's rules beside it),
      ``refused_by`` the check's name: ``not_served``, ``served_entry``, or ``dead`` (liveness: a
      shipped rule fires on its own generic instance). `cos(atan2(-x1, x0)) -> sin(atan2(x0, x1))`
      holds in permissive, but permissive's load reads its left side as `cos(atan2(?1, ?0))`, a
      state permissive's walk never reaches from it, so it never fires on its own instance;
    - ``missing``: the rest, licensed and accepted, which the file lacks (expected empty).

    The overlaps whose completion lies beyond the cell are ``beyond``, unjudged. -> ``(missing,
    refused, beyond, prefiltered, undecided)``; each overlap keeps its instance, both paths and the
    judge's tier, and ``_overlap_refusal_counts`` counts ``refused`` by name."""
    started = time.monotonic()
    unjoined = _unjoined_overlaps(engine, rule_mode, rules)
    within = [_in_cell(o, max_source, operator_max_length, literals) for o in unjoined]
    beyond = [o for o, inside in zip(unjoined, within) if not inside]
    unjoined = [o for o, inside in zip(unjoined, within) if inside]
    pairs = [_completion_pattern(o) for o in unjoined]
    judged: dict = {}
    licence = _licences(engine, rule_mode, pairs, judge, judged, max_source=max_source,
                        operator_max_length=operator_max_length, literals=literals)
    # the mint's named refusals, in the mint's order (the undecided source before the
    # rows), then the rest of the acceptance, on what is left of the licensed completions
    left: dict[int, str] = {}
    for k, o in enumerate(unjoined):
        if not licence[pairs[k]]['licensed']:
            continue
        if undecided is not None and undecided(o['completion']):
            left[k] = 'undecided'
        elif prefilter is not None and prefilter(o['completion']) is False:
            left[k] = 'prefilter'
    asked = list(dict.fromkeys(pairs[k] for k in range(len(unjoined))
                               if licence[pairs[k]]['licensed'] and k not in left))
    refusal = RuleMiner(engine)._refusals(
        asked, rule_mode, judge, judged,
        context=[(tuple(lhs), tuple(rhs)) for lhs, rhs in rules])
    accepted = {pair: refusal.get(i) for i, pair in enumerate(asked)}
    if prog is not None:
        prog.stage('overlap gate', unjoined=len(unjoined), beyond_the_cell=len(beyond),
                   judged=len(licence), seconds=round(time.monotonic() - started, 1))
    off = [pair for pair, lic in licence.items() if not lic['holds']]
    verdict_of = dict(zip(off, verdicts(off))) if verdicts is not None and off else {}
    missing, refused, prefiltered, undecided_ = [], [], [], []
    for k, (o, pair) in enumerate(zip(unjoined, pairs)):
        lic = licence[pair]
        if not lic['licensed']:
            refused.append({**o, 'tier': lic['tier'], 'refused_by': lic['refused_by'],
                            'verdict': verdict_of.get(pair)})
        elif left.get(k) == 'undecided':
            undecided_.append({**o, 'tier': lic['tier']})
        elif left.get(k) == 'prefilter':
            prefiltered.append({**o, 'tier': lic['tier']})
        elif accepted[pair] is not None:
            refused.append({**o, 'tier': lic['tier'], 'refused_by': [accepted[pair]],
                            'verdict': None})
        else:
            missing.append({**o, 'tier': lic['tier']})
    return missing, refused, beyond, prefiltered, undecided_


def _overlap_refusal_counts(refused: list) -> dict[str, int]:
    """``overlaps_refused`` counted by what refused each: every named policy or acceptance check
    in its ``refused_by``, or ``the judge`` where the judge's tier alone refuses it."""
    counts: dict[str, int] = {}
    for overlap in refused:
        for name in overlap.get('refused_by') or ['the judge']:
            counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def _split_run_checks(shard: Any, merge: Any, stop_after_length: Any, checkpoint_file: Any,
                      output_file: str | None, max_source: int,
                      split_loop: Any = False) -> None:
    """Refuse an inconsistent split of a mine across runs before anything is mined (see
    :meth:`RuleMiner.find_rules`: ``shard``, ``merge``, ``stop_after_length``,
    ``checkpoint_file``)."""
    if not isinstance(split_loop, bool):
        raise ValueError(f'split_loop is True or False, got {split_loop!r}')
    if (shard is not None or merge is not None or stop_after_length is not None
            or split_loop) and output_file is None:
        raise ValueError('a split mine (shard, merge, stop_after_length, split_loop) needs an '
                         'output_file')
    if shard is not None and not (
            isinstance(shard, tuple) and len(shard) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in shard)
            and 0 <= shard[0] < shard[1]):
        raise ValueError(f'shard must be (i, n) with 0 <= i < n, got {shard!r}')
    if shard is not None and (merge is not None or stop_after_length is not None):
        raise ValueError('a shard only scans: it takes neither merge nor stop_after_length')
    if merge is not None and (isinstance(merge, str) or not all(isinstance(p, str)
                                                                for p in merge)):
        raise ValueError('merge takes a list of shard files ([] for those beside the output)')
    if stop_after_length is not None and not (
            isinstance(stop_after_length, int) and not isinstance(stop_after_length, bool)
            and 1 <= stop_after_length < max_source):
        raise ValueError(f'stop_after_length must lie in 1..{max_source - 1}, '
                         f'got {stop_after_length!r}')
    if checkpoint_file is not None and shard is None:
        raise ValueError('checkpoint_file is the checkpoint a shard reads')


def _undecided(core: Any) -> tuple[int, int, int, int]:
    """The fail-closed miss counters the sidecar records (``soundness.interval_undecided``):
    the interval layer's horizon, node budget and unanalyzable misses and the mint's undecided
    sources, process-wide totals, with what this process's judgments moved in other processes
    (`_count_misses`)."""
    own = (core.interval_horizon_misses(), core.interval_node_budget_misses(),
           core.interval_unanalyzable_misses(), core.mint_undecided_misses())
    return (own[0] + _MISSES_ELSEWHERE[0], own[1] + _MISSES_ELSEWHERE[1],
            own[2] + _MISSES_ELSEWHERE[2], own[3] + _MISSES_ELSEWHERE[3])


# A SHARDED LENGTH (`find_rules(shard=, merge=)`): the first scan of a length's sources, the
# part of a mine that grows with the universe, runs in shards, one per machine or task, each
# from the checkpoint of the length before; the merge reads every shard and runs the rest of
# the length -- the judge loop from the shards' picks, the dedupe, the twin-shadow removal --
# and the rest of the mine, as one machine does after its own scan. A source's first pick is a
# function of the source, its global index and the rules of the shorter lengths, so the merged
# picks are the single scan's, and the files are a single machine's.
#
# A SPLIT JUDGE LOOP (`find_rules(split_loop=True)`): a run that mines the split length stops
# after a judge round that leaves sources to re-scan, its checkpoint holding the loop's state
# (`_loop_record`); the round's re-scans run in shards as the first scan does, every n-th of
# the round's sources each, and a merge reads them and judges the next round. A re-scan's pick
# is a function of the source, its global index, the targets excluded for it and the rules of
# the shorter lengths, so the rounds are a single machine's too.
_SHARD_FORMAT = 'simplipy-mine-shard/2'


def _shard_indices(n_sources: int, shard: int, shards: int) -> range:
    """The global indices of shard ``shard`` of ``shards`` among a length's ``n_sources`` sources
    in the miner's class order: every ``shards``-th, from ``shard``. Interleaved, each shard holds
    its share of every stretch of the order, so the stretches that are dear to scan (the classes
    of one operator lie together) spread over the shards."""
    return range(shard, n_sources, shards)


def _round_indices(loop: dict, shard: int, shards: int) -> list[int]:
    """The global indices shard ``shard`` of ``shards`` re-scans in a split judge loop's pending
    round: every ``shards``-th of the round's sources (``again``), from ``shard``."""
    return list(loop['again'][shard::shards])


def _shard_path(mode_file: str, length: int, shard: int, shards: int,
                round_: int | None = None) -> str:
    """The file shard ``shard`` of ``shards`` of length ``length`` writes beside its mode's file:
    of the length's first scan, or of the re-scans of judge round ``round_``."""
    part = '' if round_ is None else f'round-{round_}-'
    return f'{mode_file}.shard-{length}-{part}{shard}-of-{shards}.json'


def _rescan_request(loop: dict) -> str:
    """The digest of a split judge loop's pending round: each source to re-scan, by global
    index, with the targets excluded for it. A round's shards carry it, and the merge takes
    only shards of the round it holds."""
    import hashlib
    body = json.dumps([[idx, loop['exclusions'][idx]] for idx in loop['again']])
    return hashlib.sha256(body.encode()).hexdigest()


def _loop_record(loop: dict, length: int) -> dict:
    """A judge loop's state as a checkpoint holds it (`RuleMiner._new_loop`), the picks in the
    order the loop holds them: the next round judges them in that order."""
    return {'length': length, 'rounds': loop['rounds'],
            'picks': [[idx, src, tgt] for idx, (src, tgt) in loop['picks'].items()],
            'exclusions': [[idx, ts] for idx, ts in loop['exclusions'].items()],
            'refused_by': [[idx, ws] for idx, ws in loop['refused_by'].items()],
            'stubborn': list(loop['stubborn']), 'again': list(loop['again'])}


def _loop_from_record(record: dict) -> dict:
    """The judge loop's state a checkpoint holds (`_loop_record`)."""
    return {'rounds': record['rounds'],
            'picks': {idx: (list(src), list(tgt)) for idx, src, tgt in record['picks']},
            'exclusions': {idx: [list(t) for t in ts] for idx, ts in record['exclusions']},
            'refused_by': {idx: list(ws) for idx, ws in record['refused_by']},
            'stubborn': list(record['stubborn']), 'again': list(record['again'])}


def _read_shards(paths: list[str], mode_file: str, length: int, fingerprint: str,
                 file_mode: str, n_sources: int,
                 loop: dict | None = None) -> tuple[dict, dict, dict, tuple, int]:
    """Read the shards of a sharded length for the merge -- of its first scan, or with ``loop``
    (a judge loop stopped after a round) of the re-scans of its pending round: ``paths``, or
    every such ``<mode file>.shard-<length>-*`` file beside the mode's file when none are given.
    Each must be a shard of this mine (its checkpoint's key), mode and length over the same
    sources, of one split (and of that round and its request), and every shard of the split
    must be there exactly once with every index of its part; otherwise nothing is merged.
    -> ``(picks in global order, the shards' judged tiers, what each of those judgments moved,
    the miss counters of their scans, the number of shards)``."""
    import glob
    round_ = None if loop is None else loop['rounds'] + 1
    request = None if loop is None else _rescan_request(loop)
    what = f'length {length}' + ('' if round_ is None else f', judge round {round_}')
    if not paths:
        infix = '' if round_ is None else f'round-{round_}-'
        found_paths = glob.glob(f'{glob.escape(mode_file)}.shard-{length}-{infix}*-of-*.json')
        paths = sorted(p for p in found_paths if round_ is not None or '-round-' not in p)
    if not paths:
        raise RuntimeError(f'no shard of {what} beside {mode_file!r} to merge')
    found: dict[int, tuple[str, dict]] = {}
    shards = None
    for path in paths:
        with open(path) as file:
            data = json.load(file)
        foreign = [name for name, same in (
            ('format', data.get('format') == _SHARD_FORMAT),
            ('mine', data.get('fingerprint') == fingerprint),
            ('mode', data.get('mode') == file_mode),
            ('length', data.get('length') == length),
            ('sources', data.get('sources') == n_sources),
            ('round', data.get('round') == round_),
            ('request', data.get('request') == request)) if not same]
        if foreign:
            raise RuntimeError(f'{path!r} is not a shard of {what} of this mine: its '
                               f'{", ".join(foreign)} differ')
        shards = data['shards'] if shards is None else shards
        if data['shards'] != shards:
            raise RuntimeError(f'{path!r} is a shard of a {data["shards"]}-way split, the others '
                               f'of a {shards}-way one')
        if data['shard'] in found:
            raise RuntimeError(f'shard {data["shard"]} of {shards} is there twice: '
                               f'{found[data["shard"]][0]!r} and {path!r}')
        part = set(_shard_indices(n_sources, data['shard'], shards) if loop is None
                   else _round_indices(loop, data['shard'], shards))
        if not 0 <= data['shard'] < shards or data['scanned'] != len(part) \
                or any(idx not in part for idx, _, _ in data['picks']):
            raise RuntimeError(f'{path!r} does not hold the scan of its part of the sources')
        found[data['shard']] = (path, data)
    assert shards is not None
    missing = sorted(set(range(shards)) - set(found))
    if missing:
        raise RuntimeError(f'shard(s) {missing} of the {shards}-way split of {what} are '
                           f'missing; run them and merge again')
    picks: dict[int, tuple[list, list]] = {}
    tiers: dict = {}
    misses: dict = {}
    scanned = [0, 0, 0, 0]
    for shard in range(shards):
        data = found[shard][1]
        picks.update({idx: (list(src), list(tgt)) for idx, src, tgt in data['picks']})
        for lhs, rhs, tier, moved in data['judged']:
            tiers[(tuple(lhs), tuple(rhs))] = tier
            misses[(tuple(lhs), tuple(rhs))] = moved
        scanned = [a + b for a, b in zip(scanned, data['interval_undecided'])]
    return dict(sorted(picks.items())), tiers, misses, tuple(scanned), shards


def _judge_from_shards(judge: Callable, tiers: dict, misses: dict, processes: int) -> Callable:
    """The merge's judge: a batch the mine's judge sends to its worker pool (``judge_tiers``:
    more than one process and at least ``_JUDGE_POOL_MIN`` pairs) takes the tiers the shards
    judged when they hold every pair of it, and counts what those judgments moved
    (`_count_misses`), as the pool's workers' are counted; every other batch is judged. The
    judge is a function of the pair, so the tiers and the counters are a single machine's."""
    def judge_(pairs: list) -> list:
        keys = [(tuple(lhs), tuple(rhs)) for lhs, rhs in pairs]
        if processes > 1 and len(keys) >= _JUDGE_POOL_MIN and all(k in tiers for k in keys):
            for k in keys:
                _count_misses(misses.get(k, (0, 0, 0, 0)))
            return [tiers[k] for k in keys]
        return judge(pairs)
    return judge_


class RuleMiner:
    """The rule miner of one engine: :meth:`find_rules` and :meth:`certify_rules`.

    Stateless beyond the engine reference: mining reads the engine's compiled core and
    operator table, swaps rule sets only through the engine's copy-on-write rule
    replacement, and calls back into the engine's own ``prune_covered_rules``,
    ``is_valid`` and fingerprint methods. One mine runs per process: a module-level
    lock serializes every mine and certify entry point, however many miners are
    constructed.
    """

    def __init__(self, engine: 'SimpliPyEngine') -> None:
        self.engine = engine

    def _mode_rules(self, rule_mode: str) -> list:
        """The rules the engine holds for ``rule_mode`` (its own set)."""
        return [(tuple(lhs), tuple(rhs)) for lhs, rhs in
                (getattr(self.engine, _RULES_ATTR[rule_mode]) or [])]

    def _install(self, rule_mode: str, rules: list) -> None:
        """Install ``rules`` as ``rule_mode``'s own set, keeping the other modes' sets. The
        mine reads and judges the set in ``rule_mode``'s canon, so it is read in that one.
        THE ONE WAY THE MINE INSTALLS A SET: the core and the engine's view of it
        (``_mode_rules``) change together, so a check that installs a set beside the current
        one and puts the current one back (``_refusals``) puts back what the core held, and the
        judge loop's re-scans read the rules the mine holds."""
        rules = [(tuple(lhs), tuple(rhs)) for lhs, rhs in rules]
        self.engine._rule_canons.pop(rule_mode, None)
        if rule_mode == 'default':
            self.engine._replace_rules(rules)
        else:
            setattr(self.engine, _RULES_ATTR[rule_mode], rules)
            self.engine._replace_rules(self.engine.simplification_rules)

    def _unlicensed(self, picks: dict, rule_mode: str, judge: Callable, judged: dict,
                    dummy_variables: list[str]) -> dict:
        """The picks the mode may not ship: a pick whose pattern (the spelling the file will
        carry) ``verify.licensed`` refuses in the mode -- the judge's tier, or a named policy
        (evidence, the constant count, ground composites, the ordering, the specials,
        duplication, what the engine does itself, well-formedness) -- one of whose served
        entries (the rule as the mode loads it, orientation twins included) carries a judged
        tier the mode does not license, or that the mode's load does not serve at all.
        Verdicts are memoised by pair across rounds and lengths (``judged``).

        EVERY POLICY REFUSES HERE, where the mine first considers a pick, never dropped
        afterwards, by the tests the final gate checks: `harmonic(tan(asin(-1))) -> nan` holds and has no evidence, and
        is refused here, not dropped at the end. Among them what the engine does itself: a
        ground pick the mode's rule-less engine already takes to its right side
        (``_preempted_by``, the ``engine_owned`` policy), and a pick that does not fire on its
        own generic instances with the picks installed beside the mode's rules
        (``_dead_rules``: another rule or the mode's own simplification takes the instance
        first, `abs(tan(atan(x0)))` is `abs(x0)` in permissive before
        `abs(tan(atan(_0))) -> acosh(cosh(_0))` can match). Nothing is dropped afterwards.
        The checks are the mine's one acceptance (`_refusals`), on the picks' patterns.
        -> ``{pick key: the check that refused it}`` (``_refusals``' names)."""
        order = sorted(picks)
        patterns = [_pick_pattern(picks[idx][0], picks[idx][1], dummy_variables)
                    for idx in order]
        refused = self._refusals(patterns, rule_mode, judge, judged)
        return {order[k]: why for k, why in refused.items()}

    def _refusal_record(self, source: Any, target: Any, why: str, rule_mode: str,
                        judge: Callable, judged: dict, dummy_variables: list[str]) -> dict:
        """One refusal of a source's pick, as an incident of the judge loop records it: the
        target, who refused it -- the judge (its tier, or the tier of an entry the mode serves
        from the rule), a named policy, or liveness -- and why. ``why`` is the check of the
        acceptance (`_refusals`) that refused it."""
        if why == 'licence':
            pattern = _pick_pattern(source, target, dummy_variables)
            licence = _licences(self.engine, rule_mode, [pattern], judge, judged)[pattern]
            by, reason = (('judge', f'tier {licence["tier"]}') if not licence['holds'] else
                          ('policy', ', '.join(licence['refused_by'])))
        else:
            by, reason = {
                'served_entry': ('judge', 'an entry the mode serves from it has a tier the '
                                          'mode does not hold'),
                'not_served': ('policy', "the mode's load does not serve it"),
                'dead': ('liveness', 'it does not fire on its own generic instances'),
            }[why]
        return {'target': list(target), 'by': by, 'reason': reason}

    def _refusals(self, patterns: list, rule_mode: str, judge: Callable, judged: dict,
                  context: list | None = None) -> dict[int, str]:
        """THE ACCEPTANCE of rules the mine considers (picks, proposals, completions, promoted
        sorts, seeds), in one place: the indices of ``patterns`` it refuses, each with the first
        check that refused it. Four checks, each decided here, where the mine first considers a
        rule, and never by dropping it later:

        - ``licence``: :func:`verify.licensed` in the mode -- the judge's tier and the one policy
          predicate (``verify.policy_refusals``);
        - ``not_served``: the mode's load does not serve the rule;
        - ``served_entry``: an entry the mode serves from it (an orientation twin included) has a
          judged tier the mode does not hold (the symbolic gate, which judges what fires);
        - ``dead``: with the rules installed beside ``context`` (default: the mode's set), the
          rule does not fire on its own generic instances (liveness, ``_dead_rules``).

        Verdicts are memoised by pair (``judged``)."""
        if not patterns:
            return {}
        served = self.engine._core.ac_translate_preview(
            [(list(lhs), list(rhs)) for lhs, rhs in patterns], rule_mode=rule_mode)
        todo = list(dict.fromkeys(
            [pair for pair in patterns if pair not in judged]
            + [(tuple(lhs), tuple(rhs)) for lhs, rhs, _ in served
               if (tuple(lhs), tuple(rhs)) not in judged]))
        if todo:
            for pair, tier in zip(todo, judge(todo)):
                judged[pair] = tier
        allowed = _mode_tiers(rule_mode)
        licence = _licences(self.engine, rule_mode, patterns, judge, judged)
        out: dict[int, str] = {}
        for k, pair in enumerate(patterns):
            if not licence[pair]['licensed']:
                out[k] = 'licence'
        for k in set(range(len(patterns))) - {k for _, _, k in served}:
            out.setdefault(k, 'not_served')
        for lhs, rhs, k in served:
            if judged[(tuple(lhs), tuple(rhs))] not in allowed:
                out.setdefault(k, 'served_entry')
        live = [k for k in range(len(patterns)) if k not in out]
        if live:
            current = self._mode_rules(rule_mode)
            base = current if context is None else [(tuple(lhs), tuple(rhs))
                                                    for lhs, rhs in context]
            self._install(rule_mode, base + [patterns[k] for k in live
                                             if patterns[k] not in set(base)])
            try:
                dead = {(tuple(d[0]), tuple(d[1]))
                        for d in _dead_rules(self.engine, rule_mode, [patterns[k] for k in live])}
            finally:
                self._install(rule_mode, current)
            for k in live:
                if patterns[k] in dead:
                    out[k] = 'dead'
        return out

    def _final_gate(self, rule_mode: str, judge: Callable, judged: dict) -> tuple[list, list]:
        """THE FINAL PER-FILE GATE over the mode's installed set, a CHECK: every file spelling
        is asked ``verify.licensed`` in the mode (the judge's tier and the named policies),
        every entry the mode serves from it the judge's tier (``judged`` memoises tiers by
        pair). The file spelling is what release verification reads; the served entries are
        what fires. It drops nothing: every policy refused a pick where the mine first
        considered it (``_unlicensed``), so the refused rows are expected none, and
        ``verify-mine`` fails on a file that holds one.
        -> (the licensed rows, [[lhs, rhs, tier, refused_by] per refused row])."""
        final = self._mode_rules(rule_mode)
        served = self.engine._core.ac_served_rules_in_mode(rule_mode=rule_mode)
        entries = [(tuple(lhs), tuple(rhs)) for lhs, rhs, _ in served]
        _licences(self.engine, rule_mode, entries, judge, judged)  # one batch for the tiers
        licence = _licences(self.engine, rule_mode, final, judge, judged)
        allowed = _mode_tiers(rule_mode)
        off = {i: (licence[pair]['tier'], licence[pair]['refused_by'])
               for i, pair in enumerate(final) if not licence[pair]['licensed']}
        for (lhs, rhs), (_, _, i) in zip(entries, served):
            if judged[(lhs, rhs)] not in allowed:
                off.setdefault(i, (judged[(lhs, rhs)], []))
        return ([rule for i, rule in enumerate(final) if i not in off],
                [[list(final[i][0]), list(final[i][1]), tier, refused_by]
                 for i, (tier, refused_by) in sorted(off.items())])

    def _deshadow(self, rule_mode: str, rules: list) -> tuple[list, list]:
        """TWIN-SHADOW REMOVAL: drop every row the mode's load would mint
        anyway. A census entry ``(victim, owner, False, 'twin-shadow')`` says the victim's
        orientation twin was skipped because the owner's own row carries the identical
        canonical rewrite -- so with the owner removed the twin mints in its place and the
        served set is unchanged. The owner is dropped while its victim stays (lowest rows
        first, so of a mutual pair the earlier row is kept), and the census is re-read
        until no such entry remains. -> (kept rules, dropped rules)."""
        rules = [(tuple(lhs), tuple(rhs)) for lhs, rhs in rules]
        dropped: list = []
        while True:
            self._install(rule_mode, rules)
            gone = _twin_shadow_owners(self.engine._core.ac_shadow_census(rule_mode=rule_mode))
            if not gone:
                return rules, dropped
            dropped += [rules[i] for i in sorted(gone)]
            rules = [rule for i, rule in enumerate(rules) if i not in gone]

    def _mine_length(self, sources: list, mine: Callable, rule_mode: str, judge: Callable,
                     judged: dict, dummy_variables: list[str]) -> tuple[list, dict]:
        """THE PER-LENGTH JUDGE LOOP: mine the length, judge the picks, and
        re-scan exactly the sources whose pick the mode does not license, with that pick
        excluded, until every pick is licensed. The scan is deterministic and exclusions only
        remove refused targets, so the fixed point is the scan that consults the judge per
        candidate: another tier's pick can never shadow a licensed alternative.

        ``mine(sources, indices, exclusions)`` runs `mine_one_length` with the global source
        indices (which seed the sources and key the exclusions).

        A source whose pick the acceptance refuses ``_JUDGE_ROUNDS_MAX`` times is given up on
        -- it is not re-scanned again and gets no rule -- and listed in ``stats['given_up']``
        with the targets it excluded, who refused each and why; the loop runs on for the others,
        and the caller records the incident.

        It is the first scan of every source (``_scan_length``) and then the loop from its
        picks (``_judge_loop``); a sharded length runs the same two, the scan in the shards
        and the loop in the merge, and a split loop runs each round's re-scans in shards too
        (`_run_loop`, `_rescan`)."""
        return self._judge_loop(self._scan_length(sources, mine), sources, mine, rule_mode,
                                judge, judged, dummy_variables)

    @staticmethod
    def _scan_length(sources: list, mine: Callable, indices: list[int] | None = None) -> dict:
        """THE FIRST SCAN of a length: the pick of each source (of the sources at the global
        ``indices``, or of all) without exclusions, under the rules of the shorter lengths.
        A source's pick is a function of the source, its global index and the rules alone,
        so a scan of a part of the sources gives that part's picks of a scan of all.
        -> ``{global index: (source, target)}`` for the sources that have a pick."""
        batch = sources if indices is None else [sources[i] for i in indices]
        return {idx: (list(src), list(tgt)) for idx, src, tgt in mine(batch, indices, None)}

    def _mine_shard(self, sources: list, mine: Callable, shard: tuple[int, int], length: int,
                    rule_mode: str, judge: Callable, judged: dict, dummy_variables: list[str],
                    verbose: bool, loop: dict | None = None) -> dict:
        """One shard of a sharded length: the first scan (``_scan_length``) of the sources of
        its part (``_shard_indices``) or, with ``loop`` (a judge loop stopped after a round),
        the re-scan (``_rescan``) of its part of the round's sources (``_round_indices``); and
        the judge's tiers of what the merge's next judge round asks of its picks (their patterns
        and the entries the mode serves from them, as :meth:`_unlicensed` reads them), each with
        what its judgment moved, so the merge need not judge them again. -> the shard record:
        its picks in global order, the tiers it judged, the miss counters of its scan and the
        scan's wall time."""
        indices = (list(_shard_indices(len(sources), *shard)) if loop is None
                   else _round_indices(loop, *shard))
        known = set(judged)
        before = _undecided(self.engine._core)
        started = time.monotonic()
        picks = self._mine_tier_with_progress(
            length, len(indices),
            (lambda: self._scan_length(sources, mine, indices)) if loop is None else
            (lambda: self._rescan(loop, sources, mine, indices)), verbose)
        scanned = [now - then for now, then in zip(_undecided(self.engine._core), before)]
        scan_s = round(time.monotonic() - started, 3)
        self._unlicensed(picks, rule_mode, judge, judged, dummy_variables)
        return {'scanned': len(indices),
                'picks': [[idx, src, tgt] for idx, (src, tgt) in sorted(picks.items())],
                'judged': [[list(lhs), list(rhs), tier,
                            _JUDGMENT_MISSES.get((tuple(lhs), tuple(rhs)), [0, 0, 0, 0])]
                           for (lhs, rhs), tier in judged.items() if (lhs, rhs) not in known],
                'interval_undecided': scanned, 'scan_s': scan_s}

    def _judge_loop(self, picks: dict, sources: list, mine: Callable, rule_mode: str,
                    judge: Callable, judged: dict,
                    dummy_variables: list[str]) -> tuple[list, dict]:
        """The loop of :meth:`_mine_length` from the length's first picks (``_scan_length``):
        judge the picks, re-scan the refused sources with their picks excluded, until every
        pick is licensed or a source is given up on. -> ``(licensed picks in global order,
        stats)``; ``stats['given_up']`` holds each source given up on, with its refused targets
        in order, each with who refused it and why (``_refusal_record``)."""
        loop = self._new_loop(picks)
        self._run_loop(loop, sources, mine, rule_mode, judge, judged, dummy_variables)
        return self._loop_outcome(loop, sources, rule_mode, judge, judged, dummy_variables)

    @staticmethod
    def _new_loop(picks: dict) -> dict:
        """A judge loop's state from a length's first picks: the picks it holds (by global
        index, in the order it judges them), the targets excluded for each source and why each
        was refused, the sources given up on, the rounds judged, and the sources the last round
        left to re-scan (``again``)."""
        return {'picks': dict(picks), 'exclusions': {}, 'refused_by': {}, 'stubborn': [],
                'rounds': 0, 'again': []}

    def _judge_round(self, loop: dict, rule_mode: str, judge: Callable, judged: dict,
                     dummy_variables: list[str]) -> None:
        """One round of the judge loop: the picks the mode does not license are excluded, and
        each one's source is to be re-scanned (``again``) or, refused ``_JUDGE_ROUNDS_MAX``
        times, given up on."""
        loop['rounds'] += 1
        bad = self._unlicensed(loop['picks'], rule_mode, judge, judged, dummy_variables)
        again: list[int] = []
        for idx in sorted(bad):
            loop['exclusions'].setdefault(idx, []).append(loop['picks'].pop(idx)[1])
            loop['refused_by'].setdefault(idx, []).append(bad[idx])
            (loop['stubborn'] if len(loop['exclusions'][idx]) >= _JUDGE_ROUNDS_MAX
             else again).append(idx)
        loop['again'] = again

    @staticmethod
    def _rescan(loop: dict, sources: list, mine: Callable,
                indices: list[int] | None = None) -> dict:
        """The re-scan of a judge round's sources (``again``, or those at the global
        ``indices``), each with the targets excluded for it. -> ``{global index: (source,
        target)}`` for the sources that have a pick, in the round's order."""
        indices = list(loop['again'] if indices is None else indices)
        return {idx: (list(src), list(tgt)) for idx, src, tgt in mine(
            [sources[i] for i in indices], indices, {i: loop['exclusions'][i] for i in indices})}

    @staticmethod
    def _rescanned(loop: dict, picks: dict) -> dict:
        """A judge loop whose pending round's re-scans are ``picks`` (``_rescan``, here or in
        shards): they join its picks in the round's order, as a re-scan here inserts them."""
        for idx in loop['again']:
            if idx in picks:
                loop['picks'][idx] = picks[idx]
        loop['again'] = []
        return loop

    def _run_loop(self, loop: dict, sources: list, mine: Callable, rule_mode: str,
                  judge: Callable, judged: dict, dummy_variables: list[str],
                  split: bool = False) -> bool:
        """Judge rounds and re-scan the refused sources here until a round re-scans nothing ->
        ``False``; with ``split``, end after the first round that leaves sources to re-scan ->
        ``True`` (the caller writes the state, and the round's re-scans run in shards or on the
        resume)."""
        while True:
            self._judge_round(loop, rule_mode, judge, judged, dummy_variables)
            if not loop['again']:
                return False
            if split:
                return True
            loop['picks'].update(self._rescan(loop, sources, mine))
            loop['again'] = []

    def _loop_outcome(self, loop: dict, sources: list, rule_mode: str, judge: Callable,
                      judged: dict, dummy_variables: list[str]) -> tuple[list, dict]:
        """A settled judge loop's licensed picks in global order and its stats (`_judge_loop`)."""
        picks, exclusions = loop['picks'], loop['exclusions']
        stats = {'judge_rounds': loop['rounds'],
                 'excluded': sorted([list(sources[i]), tgt] for i, ts in exclusions.items()
                                    for tgt in ts),
                 'licensed': len(picks),
                 'given_up': [{'source': list(sources[i]),
                               'refused': [self._refusal_record(sources[i], tgt, why, rule_mode,
                                                                judge, judged, dummy_variables)
                                           for tgt, why in zip(exclusions[i],
                                                               loop['refused_by'][i])]}
                              for i in sorted(loop['stubborn'])]}
        return [picks[i] for i in sorted(picks)], stats

    def _mining_sample_x(self, n_rows: int, n_vars: int, rng: np.random.Generator) -> np.ndarray:
        """Sample the mine's numerical evaluation matrix X: the one sampler the judge's strict
        lane reads too (`verify._contract.mine_rows`, where the mixture is documented)."""
        from .verify._contract import mine_rows
        return mine_rows(n_rows, n_vars, rng)

    @staticmethod
    def _confirm_kwargs(X_confirm: np.ndarray | None, X_data: np.ndarray, min_informative: int,
                        seed: int) -> dict[str, Any]:
        """Stage 2's arguments for the core's scan entries: the independent, wider X every
        numeric pick is re-certified on before it may mint, with the evidence floor scaled
        to its row count. Empty when the mine runs with ``confirm=False``.

        Confirmation runs INSIDE the scan (``Acceptor::confirm``): an unconfirmed pick yields
        to the next candidate. Its seed is order-free -- the core adds a hash of both sides
        of the pair to ``seed`` -- so a pair's verdict never depends on what else was judged.
        """
        if X_confirm is None:
            return {}
        return {'confirm_x': X_confirm.flatten(order='C').tolist(),
                'confirm_rows': X_confirm.shape[0],
                'confirm_min_informative': max(1, round(min_informative * X_confirm.shape[0]
                                                        / X_data.shape[0])),
                'confirm_seed': seed}

    def _certify_one(self, source: tuple[str, ...], hint: Any, library: Any, vocabulary: set,
                     max_target_pattern_length: int | None, fit: dict[str, Any], seed: int,
                     confirm: dict[str, Any],
                     rule_mode: str,
                     excluded: Any = ()) -> tuple[list[str] | None, str | None, str | None]:
        """THE certification chain for one proposed source, shared by :meth:`certify_rules`
        and the proposal channel of :meth:`find_rules`.

        First the library scan, with the engine's own result as the mark to beat; only when
        it finds nothing, the hint, judged by the SAME acceptance (``judge_hint``: the
        licences against the mark, the pair judgment on the mine's X, then stage 2). Both
        run stage-2 confirmation inside (``confirm``). Returns ``(target, certificate,
        refusal)``: certificate ``'minimal'`` (scan) or ``'verified'`` (hint); with no
        target, ``refusal`` names why the hint was refused (None without a hint).

        NO TOKEN-LENGTH BAR on a hint: a proposed rule need not shorten the token count.
        Descent is decided by the serve ordering; the predicate G7 and the serve-time
        `oriented` check apply.

        ``excluded``: the targets the judge loop refused for this source; both arms skip
        their class (a hint of an excluded class is refused as ``'excluded'``).
        """
        exclusions = [list(t) for t in excluded]
        core = self.engine._core
        assert core is not None
        target = core.find_rule_lib(list(source), library, max_target_pattern_length, seed=seed,
                                    rule_mode=rule_mode, exclusions=exclusions, **fit, **confirm)
        if target is not None:
            return list(target), 'minimal', None
        if hint is None:
            return None, None, None
        hint = [str(t) for t in hint]
        if not _tokens_in_vocabulary(hint, vocabulary) or not self.engine.is_valid(hint):
            return None, None, 'vocabulary'
        ok, why = core.judge_hint(list(source), hint, library, seed=seed,
                                  rule_mode=rule_mode, exclusions=exclusions, **fit, **confirm)
        return (hint, 'verified', None) if ok else (None, None, why)

    def _mine_tier_with_progress(self, length: int, n_sources: int, mine_call: Callable, verbose: bool) -> Any:
        """Run one length tier's ``mine_one_length`` (a single blocking, rayon-parallel call) while a
        daemon thread polls the core's within-tier ``mining_progress()`` and prints a rate / ETA /
        RSS line, so a long tier is not an opaque wait. Quick early reports (20 / 60 / 180 s), then
        every ``SIMPLIPY_MINE_PROGRESS_INTERVAL`` seconds (default 600). No effect unless ``verbose``."""
        if not verbose:
            return mine_call()
        import threading
        import time
        try:
            interval = float(os.environ.get('SIMPLIPY_MINE_PROGRESS_INTERVAL', '600'))
        except ValueError:
            interval = 600.0

        def _rss_gb() -> float:
            try:
                with open('/proc/self/status') as status:
                    for line in status:
                        if line.startswith('VmRSS:'):
                            return int(line.split()[1]) / 1048576
            except OSError:
                pass
            return float('nan')

        def _fmt(sec: float) -> str:
            if sec != sec or sec == float('inf'):
                return '?'
            isec = int(sec)
            hours, isec = divmod(isec, 3600)
            mins, isec = divmod(isec, 60)
            return f'{hours}h{mins:02d}m' if hours else (f'{mins}m{isec:02d}s' if mins else f'{isec}s')

        t0 = time.perf_counter()

        def _report() -> None:
            done, total = self.engine._core.mining_progress()
            total = total or n_sources
            elapsed = time.perf_counter() - t0
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (total - done) / rate if rate > 0 else float('inf')
            pct = 100.0 * done / total if total else 0.0
            print(f'  Length {length}: {done:,}/{total:,} sources ({pct:.1f}%) | {rate:,.0f} src/s'
                  f' | ETA {_fmt(eta)} | elapsed {_fmt(elapsed)} | RSS {_rss_gb():.1f} GB', flush=True)

        stop = threading.Event()

        def _monitor() -> None:
            schedule = [20.0, 60.0, 180.0]   # quick early confirmations that it is alive + moving
            i, last = 0, 0.0
            while not stop.is_set():
                elapsed = time.perf_counter() - t0
                due = schedule[i] if i < len(schedule) else last + interval
                if elapsed >= due:
                    _report()
                    last = elapsed
                    if i < len(schedule):
                        i += 1
                stop.wait(5.0)

        monitor = threading.Thread(target=_monitor, daemon=True)
        monitor.start()
        try:
            return mine_call()
        finally:
            stop.set()
            monitor.join(timeout=2.0)
            _report()   # final within-tier line before the end-of-tier summary

    def _find_rules_native(
            self,
            expressions_of_length: dict[int, set[tuple[str, ...]]],
            max_source_pattern_length: int,
            max_target_pattern_length: int | None,
            dummy_variables: list[str],
            X_data: np.ndarray,
            constants_fit_challenges: int,
            constants_fit_retries: int,
            output_file: str | None,
            prune: bool | str,
            verbose: bool,
            interrupted: Callable[[], bool],
            rtol: float = 1e-9,
            atol: float = 1e-12,
            min_informative: int = 128,
            mine_seed: int = 42,
            confirm_seed: int = 43,
            X_confirm: np.ndarray | None = None,
            relaxed_kruskal: bool = True,
            provenance: dict | None = None,
            proposal_entries: list[tuple[tuple[str, ...], tuple[str, ...] | None]] | None = None,
            leaf_nodes: list[str] | None = None,
            promote_sorts: bool = True,
            symbolic_gate: bool = True,
            snapshot_at: dict[int, str] | None = None,
            rule_mode: str = 'default',
            initial_rules: list | None = None,
            finals: dict[str, list] | None = None,
            judge: Callable | None = None,
            judge_warn_s: float = JUDGE_WARN_S,
            judge_fail_s: float = JUDGE_FAIL_S,
            cells: dict[tuple[str, str | None], list] | None = None,
            offer_final_rules: bool = False,
            judge_processes: int = 4,
            operator_max_length: dict | None = None,
            shard: tuple[int, int] | None = None,
            merge: list[str] | None = None,
            stop_after_length: int | None = None,
            checkpoint_file: str | None = None,
            node_budget: int | None = None,
            split_loop: bool = False) -> str:
        """Phase 2 of :meth:`find_rules` on the compiled Rust core (``simplipy._core``), for
        ONE file: ``rule_mode`` is the mode the file serves, and its mine runs in that mode
        throughout (marks, sources, library, acceptance, the rules installed so far). The
        file's rules are written and recorded in ``finals[rule_mode]``, and every cell it
        finishes (a ladder snapshot or the file) in ``cells[(rule_mode, cell path)]``. With
        ``offer_final_rules``, the permissive mine is offered the strict cell of the same path
        through its proposal lane (see :meth:`find_rules`). ``expressions_of_length`` is the
        universe the cell enumerates (``_universe``) and ``operator_max_length`` its per-length
        operator set, which the cell test of the completion step and the overlap gate reads.
        ``shard``, ``merge``, ``stop_after_length`` and ``checkpoint_file`` split a length
        across runs (see :meth:`find_rules`). Returns how the mode ended: ``'final'`` (its file
        written), ``'reused'`` (its file was finished) or ``'stopped'`` (a shard written, or the
        length ``stop_after_length`` checkpointed).

        Mirrors the pure-Python worker pool, but correctly against the core: per source
        length (shortest first), each source is Kruskal-pruned against the rules found so
        far and searched for an equivalent shorter candidate; the growing rule set is
        installed in the core between lengths (``_install``), which the Python pool cannot
        do (the core is immutable from forked workers, so it would mine nothing).
        Parallelism is rayon over all cores; cap it with ``RAYON_NUM_THREADS``.

        ``proposal_entries`` (with its token universe ``leaf_nodes``) is the optional
        proposal channel: after the length loop completes and BEFORE the optional prune
        (a certified proposal is a rule like any other and must survive or fall in the
        same prune), each proposal is certified against the just-mined state via
        :meth:`_certify_proposals`, reusing this mine's candidate library, evaluation
        matrices and seeds.

        ``snapshot_at`` emits the SHORTER CELLS the climb passes through (see
        :meth:`find_rules`). The post-mine stages are factored into one closure precisely
        so that every cell -- snapshotted or final -- goes through the identical block.
        """
        assert self.engine._core is not None
        if judge is None:
            judge = functools.partial(judge_tiers, warn_s=judge_warn_s, fail_s=judge_fail_s)

        # THE TARGET BOUND IS mu, NOT TOKENS.
        # `max_target_pattern_length=None` now admits EVERY enumerated expression to the
        # candidate library and lets the scan stop at the first mu tier that cannot descend
        # below the source's mark -- the same predicate acceptance already applied, so the
        # split between a token bound for search and mu for acceptance is gone.
        #
        # This is a WIDENING, and deliberately so: a longer target can be strictly cheaper
        # (`1/5` -> `0.2`, `pow(inf,x)` -> `exp(inf*x)`), and `max_source_pattern_length - 1`
        # refused exactly those without ever pricing them. An explicit integer still caps the
        # library, for callers that want a small one; it is no longer the criterion.
        if max_target_pattern_length is None:
            max_candidate_length = max_source_pattern_length
        else:
            max_candidate_length = max_target_pattern_length

        # `sorted` inner iteration: set order is PYTHONHASHSEED-dependent, and the checker
        # accepts the FIRST passing candidate -- unsorted iteration makes the mined rule set
        # non-reproducible run-to-run.
        candidates = [
            list(expression)
            for length in sorted(expressions_of_length)
            if length <= max_candidate_length
            for expression in sorted(expressions_of_length[length])
        ]
        library = self.engine._core.build_candidate_library(
            candidates, list(dummy_variables), X_data.flatten(order='C').tolist(), X_data.shape[0],
            rule_mode=rule_mode)
        file_mode = dict(_MINE_MODES)[rule_mode]
        out_file = None if output_file is None else _mode_paths(output_file)[file_mode]
        if verbose:
            print(f'=== mining the {file_mode} file (rule mode {rule_mode})')
        if verbose:
            print(f'Candidate library: {library.n_candidates:,} candidates'
                  f' ({library.n_filtered:,} var-free filtered)')

        # The mode's own existing rules (empty after reset_rules=True) join the Kruskal pruning
        # and the final deduplicated set; another mode's set never seeds this one.
        rules = [(tuple(lhs), tuple(rhs)) for lhs, rhs in (
            initial_rules if initial_rules is not None else self._mode_rules(rule_mode))]

        # --- The post-pass: what turns a raw mined rule set into a CELL ARTIFACT ---
        # A closure, because the ladder runs it MORE THAN ONCE. A (7,4) climb passes through
        # the (5,4) and (6,4) cells on its way up and each of those is a publishable artifact
        # in its own right (see `snapshot_at`). Running the IDENTICAL block for every cell is
        # what makes a snapshot equal to a one-shot mine of that cell; a second copy of these
        # stages would be free to drift from this one.
        def _finalize(mined: list, out_path: str | None, prov: dict | None,
                      cell_source_length: int = max_source_pattern_length) -> list:
            self._install(rule_mode, list(mined))
            # --- Census reconciliation state -------------------------------------
            # The proposal census is written at CERTIFICATION time, upstream of three
            # stages that may each still drop a certified pair (both
            # covered-prunes, sort promotion). `_watch` follows every certified pair
            # through them and `_drops` records WHICH stage took it and WHY, so the
            # sidecar can carry a terminal outcome instead of a stale claim.
            # One LANE per batch the proposal channel certifies -- the proposals, then the
            # files offered to the permissive mine -- as (outcomes, trail, watch).
            _lanes: list[tuple[dict, list, dict]] = []
            _drops: dict = {}
            _offered_trail: list | None = None

            def _note_drops(stage: str, reason_of: Callable[[Any], str]) -> None:
                """Attribute every watched pair that left the ruleset during `stage`."""
                watched = {identity for _, _, watch in _lanes for identity in watch}
                if not watched:
                    return
                alive = {_rule_identity(lhs, rhs, dummy_variables)
                         for lhs, rhs in self._mode_rules(rule_mode)}
                for identity in watched:
                    if identity not in _drops and identity not in alive:
                        _drops[identity] = (stage, reason_of(identity))

            def _ids() -> dict:
                """The set's rules by identity (`_rule_identity`: one key for every spelling a
                rule wears between the scan and the artifact)."""
                return {_rule_identity(lhs, rhs, dummy_variables): (lhs, rhs)
                        for lhs, rhs in self._mode_rules(rule_mode)}

            def _ledger(stage: str, before: dict, reason_of: Callable[[Any], str]) -> None:
                """THE DROP LEDGER: every rule of `before` (`_ids`) whose identity left the set
                during `stage`, recorded in the sidecar (`dropped`) with the stage and why, so a
                diff of two mines explains every rule from their sidecars alone."""
                if prov is None:
                    return
                now = _ids()
                prov.setdefault('dropped', []).extend(
                    {'rule': [list(lhs), list(rhs)], 'stage': stage,
                     'reason': reason_of(identity)}
                    for identity, (lhs, rhs) in before.items() if identity not in now)

            def _accept(pairs: list, context: list) -> set:
                """The mine's acceptance (`_refusals`) for promotion's rungs and seeds."""
                return set(self._refusals([(tuple(lhs), tuple(rhs)) for lhs, rhs in pairs],
                                          rule_mode, judge, judged, context))

            def _deshadow_installed(stage: str) -> None:
                """TWIN-SHADOW REMOVAL where rules join the set outside a length (a lane of the
                proposal channel, a promotion): the test the per-length loop applies to each
                length's picks (`_deshadow`), so the final gate finds no twin-shadow owner to
                report. Each row it drops is recorded under ``stage``."""
                _held = _ids()
                kept, gone = self._deshadow(rule_mode, self._mode_rules(rule_mode))
                self._install(rule_mode, kept)
                _ledger(stage, _held, lambda _identity: 'twin-shadowed')
                if gone:
                    _note_drops(stage, lambda _identity: 'twin-shadowed')
                    if prov is not None:
                        prov.setdefault('twin_shadowed', {}).setdefault(stage, []).extend(
                            [list(lhs), list(rhs)] for lhs, rhs in gone)

            def _lane(entries: list, stage: str, lane_judge: Callable | None = None,
                      prog: Any = None) -> tuple[dict, list, dict]:
                """Certify one batch through the proposal channel and merge it. A proposal its
                judge loop gives up on is recorded as an incident of ``stage``."""
                _held = _ids()
                outcomes, trail, judge_loop = self._certify_proposals(
                    entries, library,
                    leaf_nodes if leaf_nodes is not None else list(dummy_variables),
                    dummy_variables, X_data, X_confirm, max_target_pattern_length,
                    constants_fit_challenges, constants_fit_retries, rtol, atol,
                    min_informative, mine_seed, confirm_seed, verbose, rule_mode,
                    lane_judge or judge, judged, prog=prog, node_budget=node_budget,
                    unmined=_unmined(operator_max_length))
                for incident in judge_loop.pop('given_up'):
                    _given_up({'mode': file_mode, 'length': len(incident['source']),
                               'stage': stage, **incident}, prov)
                # Arm the census watch on the pairs the census currently calls certified.
                # `deduplicate_rules` has already folded the batch in, so a pair missing
                # from the ruleset ALREADY lost the merge -- attributed here, not left to
                # the fail-closed hole check at the end.
                _lanes.append((outcomes, trail, {
                    _rule_identity(e['source'], e['target'], dummy_variables): i
                    for i, e in enumerate(trail) if e['verdict'] == 'certified'}))
                _note_drops('merge', lambda _identity: 'folded-by-deduplicate')
                _ledger('merge', _held, lambda _identity: 'folded-by-deduplicate')
                # The batch joins the set as a length's picks do: through the merge, then the
                # twin-shadow removal.
                _deshadow_installed('merge_twin_shadow')
                return outcomes, trail, judge_loop
            # Proposal channel: certify externally proposed rules against the just-mined
            # state, BEFORE the optional prune. Skipped on interrupt: a partial mine is not
            # the rule state the proposals were aimed at, and a clean abort must stay cheap.
            # An explicitly-given EMPTY batch still runs (and records all-zero outcome
            # counts): the sidecar must show the channel ran, not silently omit it.
            if proposal_entries is not None and not interrupted():
                outcomes, trail, judge_loop = _lane(proposal_entries, 'proposals')
                if prov is not None and 'proposals' in prov:
                    prov['proposals']['outcomes'] = outcomes
                    prov['proposals']['judge_loop'] = judge_loop
                    # The per-candidate verdict trail travels WITH the artifact: an aggregate
                    # tally cannot be audited (it never says which candidate died at which gate).
                    prov['proposals']['trail'] = trail
            # THE OFFERED FILE (`offer_final_rules`): permissive includes strict, and a per-mode mine
            # finds only what its own scan reaches, so the permissive mine -- the last -- is
            # offered the finished strict cell of the same path through the same channel. Every strict
            # rule holds in permissive; each is certified by permissive's own acceptance (its
            # mint certifies what strict's lane certifies, its judge licenses what strict holds) and
            # enters as any proposal does, under permissive's own ordering and liveness (a source
            # the engine already takes at least as low reads `already_covered`). Each rule is
            # offered at permissive's reading of its left side (`_permissive_reading`), the state
            # its walk starts from, so the adopted rule fires where permissive's rules are tried.
            # The coverage gate checks the result. The sidecar pins the file by its sha256.
            if offer_final_rules and rule_mode == 'permissive' and not interrupted():
                files: dict = {}
                entries: list = []
                for file_key, other in (('strict', 'default'),):
                    if cells is None or (other, out_path) not in cells:
                        raise RuntimeError(
                            f'the permissive cell {out_path!r} has no finished {file_key} '
                            f'cell to be offered')
                    other_rules = cells[(other, out_path)]
                    files[file_key] = {
                        'file': (None if out_path is None
                                 else os.path.basename(_mode_paths(out_path)[file_key])),
                        'sha256': _rules_sha256(other_rules), 'count': len(other_rules)}
                    for lhs, rhs in other_rules:
                        target = _slots_to_variables(rhs, dummy_variables)
                        entries.append((_permissive_reading(
                            self.engine, _slots_to_variables(lhs, dummy_variables), target),
                            target))
                entries = list(dict.fromkeys(entries))  # file order
                outcomes, _offered_trail, judge_loop = _lane(entries, 'offered')
                if prov is not None:
                    prov['offered'] = {'files': files, 'count': len(entries),
                                       'outcomes': outcomes, 'judge_loop': judge_loop}
            # THE FILE IS WHAT THIS MODE LICENSES: every rule was decided where the mine first
            # considered it (`_refusals`: the licence, the entries it serves, liveness) -- picks,
            # proposals, completions, promoted sorts and seeds alike -- so the final gate, at the
            # end, on what ships, only CHECKS the file's own spellings and the entries the mode
            # serves from them, with the loop's judge and memo. Nothing is dropped: a file a rule
            # of which would fail a gate fails finalization, naming the rule.
            gate: dict = {'unlicensed': [], 'preempted': []}

            def _final_gate() -> None:
                if not (symbolic_gate and self._mode_rules(rule_mode) and not interrupted()):
                    return
                gate['unlicensed'] = self._final_gate(rule_mode, judge, judged)[1]
            if prune == 'covered':
                _held = _ids()
                self.engine.prune_covered_rules(verbose=verbose, rule_mode=_file_mode(rule_mode))
                _ledger('prune_covered', _held,
                        lambda _identity: 'behaviourally-covered-by-remaining-rules')
                # The prune removes only rules the REMAINING set already reaches,
                # so a certified proposal dropped here is still served compositionally
                # -- a harmless drop, but one the census must still name.
                _note_drops('prune_covered',
                            lambda _identity: 'behaviourally-covered-by-remaining-rules')
            elif prune:
                raise ValueError(
                    "prune=True (the redundant-rule prune) died with the legacy kernel; "
                    "use prune='covered' (AC-judged behavioral coverage) or prune=False")
            # Sort promotion: ask the judge of every rule (mined + proposed) at the stronger
            # `_`/`!` sorts and ship it at the strongest it licenses (see `simplipy.promotion`),
            # with the mine's judge. Runs AFTER
            # the prune so promotion works on the already-reduced rule set (the promotion carries
            # its own subsumption/derivability refund for the instances a promoted rule newly
            # covers). Emits the deployment-strength ruleset directly.
            if promote_sorts and not interrupted():
                from .promotion import promote
                _held = _ids()
                kept, promotion_report = promote(self._mode_rules(rule_mode), self.engine,
                                                 verbose=verbose, rule_mode=_file_mode(rule_mode),
                                                 judge=judge, accept=_accept)
                self._install(rule_mode, kept)
                # Promotion drops a rule only in its derivability refund (its lists name the
                # rules each rung promoted, which stay).
                _promo_reason = {
                    _rule_identity(item[0], item[1], dummy_variables): bucket
                    for bucket, items in promotion_report.items()
                    if isinstance(items, list)
                    for item in items if len(item) >= 2}
                _note_drops('sort_promotion',
                            lambda identity: _promo_reason.get(identity, 'derivable-refund'))
                _ledger('sort_promotion', _held,
                        lambda identity: _promo_reason.get(identity, 'derivable-refund'))
                # A promoted spelling joins the set as a length's picks do.
                _deshadow_installed('sort_promotion_twin_shadow')
                if verbose:
                    print(f'Sort promotion: {promotion_report.get("stage_counts")}')
                if prov is not None:
                    prov['sort_promotion'] = promotion_report.get('stage_counts')
                # POST-PROMOTION covered-prune (fold unification): the
                # ladder's seeded identities (`* 0 !0 -> 0`, the multiplicative
                # twins) and the promoted sorts only exist AFTER promotion, so the
                # pre-promotion prune cannot see that thousands of pure-literal
                # ground rows (`* 0 cos 1 -> 0`) are wildcard-derivable instances.
                # A second prune with the final ruleset live removes exactly the
                # redundant instances; genuinely novel ground rules (`cos 0 -> 1`)
                # have no wildcard cover and survive.
                if prune == 'covered':
                    _held = _ids()
                    self.engine.prune_covered_rules(verbose=verbose, rule_mode=_file_mode(rule_mode))
                    _ledger('prune_covered_post_promotion', _held,
                            lambda _identity: 'behaviourally-covered-by-remaining-rules')
                    _note_drops('prune_covered_post_promotion',
                                lambda _identity: 'behaviourally-covered-by-remaining-rules')
            # OVERLAP COMPLETION: where two rules overlap at an instance and the two paths end
            # in different states (`_unjoined_overlaps`), the rule between them, the dearer
            # state to the cheaper, goes through the proposal channel: the mine's own scan,
            # hint arm, stage-2 confirmation and judge loop, nothing bespoke. It runs on the
            # promoted set, as the overlaps a stronger sort opens exist only there, and what it
            # certifies goes through the same prune and promotion. A certified completion can
            # overlap again, so the pass repeats TO ITS FIXPOINT: each round reads the set the
            # overlap gate reads and asks the gate's question,
            # and a completion the mode did not license is asked again on the next round's set;
            # the pass ends when a round offers nothing new or certifies nothing. Only
            # completions within the mine's cell are offered (`_in_cell`): a longer source lies
            # outside the universe the mine enumerates, and completing there breeds without
            # end: on the reduced length-4 strict mine, offering every unjoined overlap took the file
            # from 543 rules to 1,022 in one round, and the next round offered 13,772. So does a
            # source of the mine's length with a literal the universe lacks, a fully numeric part
            # of a longer instance written as one number (`floor(11 - x0)`): on the length-4
            # strict mine over the literals -10..10, the rounds certified 40, 64, 205 and 820
            # rules, all but four on such sources, and the fifth offered 3,925.
            _literals = _cell_literals(
                self.engine, leaf_nodes if leaf_nodes is not None else dummy_variables, rule_mode)
            _completion: list = []
            _tried: dict = {}
            from .progress import Progress
            _cprog = Progress(verbose, prefix='  [complete] ')

            def _timed_judge(pairs: list) -> list:
                _t0 = time.monotonic()
                _cprog.write(f'judging {len(pairs)} pairs')
                tiers = judge(pairs)
                _cprog.write(f'judged {len(pairs)} pairs in {time.monotonic() - _t0:.1f}s')
                return tiers

            _round = -1
            while not interrupted() and _round + 1 < _COMPLETION_ROUNDS:
                _round += 1
                _t_round = time.monotonic()
                _entries = []
                _unjoined = _unjoined_overlaps(self.engine, rule_mode,
                                               self._mode_rules(rule_mode), prog=_cprog)
                _within = [o for o in _unjoined
                           if _in_cell(o, cell_source_length, operator_max_length, _literals)]
                # only a completion the mode licenses is offered (the overlap gate's question):
                # one the judge refuses or a named policy refuses is no rule to mine
                # a completion is offered again once the set it was mined against has moved:
                # the mint reads the set's answer as the mark to beat
                # (by its sha256, not Python's seeded hash: a collision is negligible and no
                # answer depends on the interpreter's hash seed)
                _set = _rules_sha256(sorted(self._mode_rules(rule_mode)))
                _fresh = [o for o in _within
                          if _tried.get((tuple(o['completion'][0]),
                                         tuple(o['completion'][1]))) != _set]
                _licence = _licences(self.engine, rule_mode,
                                     [_completion_pattern(o) for o in _fresh], _timed_judge,
                                     judged, max_source=cell_source_length,
                                     operator_max_length=operator_max_length, literals=_literals)
                for o in _fresh:
                    pair = (tuple(o['completion'][0]), tuple(o['completion'][1]))
                    if _tried.get(pair) != _set and _licence[_completion_pattern(o)]['licensed']:
                        _tried[pair] = _set
                        _entries.append(pair)
                _cprog.stage(f'round {_round + 1}', rules=len(self._mode_rules(rule_mode)),
                             unjoined=len(_unjoined), within_the_cell=len(_within),
                             new_completions=len(_entries))
                if not _entries:
                    break
                _before = set(self._mode_rules(rule_mode))
                outcomes, _ctrail, judge_loop = _lane(_entries, 'completion', _timed_judge, _cprog)
                # every completion offered, with the verdict that kept it out or let it in
                _completion.append({'offered': len(_entries), 'outcomes': dict(outcomes),
                                    'trail': _ctrail,
                                    'judge_rounds': judge_loop['judge_rounds'],
                                    'seconds': round(time.monotonic() - _t_round, 1)})
                _cprog.stage(f'round {_round + 1} certified', **dict(outcomes),
                             seconds=round(time.monotonic() - _t_round, 1))
                if not outcomes['certified']:
                    break
                if prune == 'covered':
                    _held = _ids()
                    self.engine.prune_covered_rules(verbose=verbose, rule_mode=_file_mode(rule_mode))
                    _ledger('prune_covered_completion', _held,
                            lambda _identity: 'behaviourally-covered-by-remaining-rules')
                    _note_drops('prune_covered_completion',
                                lambda _identity: 'behaviourally-covered-by-remaining-rules')
                # Promotion takes `?`-sorted rules: the set is promoted already, so the
                # completions alone are (promoting a promoted rule again dropped `max(1,
                # cos(!0)) -> 1` and 37 more rows of a reduced length-4 file).
                _added = [r for r in self._mode_rules(rule_mode) if r not in _before]
                if promote_sorts and _added:
                    from .promotion import promote
                    _rest = [r for r in self._mode_rules(rule_mode) if r not in set(_added)]
                    _held = _ids()
                    kept, _report = promote(
                        _added, self.engine, verbose=verbose, rule_mode=_file_mode(rule_mode),
                        judge=judge,
                        accept=lambda pairs, context: _accept(pairs, _rest + list(context)))
                    # Promotion seeds the cancellation identities into a set that lacks them;
                    # the promoted set holds them already, so a batch's seeds are not its rows
                    # (seeded again, `- !0 !0 -> 0` and `* 0 !0 -> 0` twin-shadowed their own
                    # rows in the reduced length-4 permissive file).
                    _seeded = {(tuple(entry[0]), tuple(entry[1]))
                               for entry in _report['promoted_bang']
                               if str(entry[2]).startswith('seed')}
                    _added_set = set(_added)
                    self._install(rule_mode, [r for r in self._mode_rules(rule_mode)
                                              if r not in _added_set]
                                  + [(tuple(lhs), tuple(rhs)) for lhs, rhs in kept
                                     if (tuple(lhs), tuple(rhs)) not in _seeded])
                    _note_drops('sort_promotion_completion',
                                lambda _identity: 'derivable-refund')
                    _ledger('sort_promotion_completion', _held,
                            lambda _identity: 'derivable-refund')
                    _deshadow_installed('sort_promotion_completion_twin_shadow')
                    if prune == 'covered':
                        _held = _ids()
                        self.engine.prune_covered_rules(verbose=verbose, rule_mode=_file_mode(rule_mode))
                        _ledger('prune_covered_completion', _held,
                                lambda _identity: 'behaviourally-covered-by-remaining-rules')
                        _note_drops('prune_covered_completion',
                                    lambda _identity: 'behaviourally-covered-by-remaining-rules')
            if prov is not None:
                prov['completion'] = _completion
            # SOUNDNESS PROVENANCE, second half: the fail-closed miss counters -- the interval
            # layer's three and the mint's own (`mint`: sources it could not judge) -- read AFTER
            # the mine as deltas over this mine's baseline: the exposure ("how often could a
            # check not decide?") is a recorded number, never assumed zero. The counters mark
            # UNDECIDED verdicts whose callers rejected (lost recall, not lost soundness).
            if prov is not None:
                prov['soundness']['interval_undecided'] = dict(zip(
                    ('horizon', 'node_budget', 'unanalyzable', 'mint'),
                    (now - base for now, base in zip(_undecided(self.engine._core),
                                                     _ivl_baseline))))
            # The census must describe the ARTIFACT, not the moment of
            # certification. Runs before ANY of it is written (artifact and sidecar
            # alike) and fails closed on a certified pair that is neither present nor
            # attributable -- a census that can advertise an absent rule is exactly the
            # defect this reconciliation exists to make impossible.
            # The final gate on what ships (see `_final_gate` above), then the preemption
            # gate: a ground rule the mode's constructor already performs cannot fire;
            # expected 0, since the mark contains the constructor.
            _final_gate()
            final = self._mode_rules(rule_mode)
            # The preemption and liveness gates CHECK what ships and drop nothing: a pick
            # that states what the engine does itself is refused where the mine first considers
            # it (`_unlicensed`), so both are expected empty, and `verify-mine` fails on a file
            # that holds one.
            gate['preempted'] = [[list(lhs), list(rhs)] for lhs, rhs in final
                                 if _preempted_by(self.engine, lhs, rhs, file_mode)]
            gate['dead'] = _dead_rules(self.engine, rule_mode, final)
            # The overlap gate on what ships (expected no licensed completion missing): the
            # overlaps that do not join, the judge-licensed completions the file lacks and the
            # refused ones with the judge's reason, recorded, not dropped.
            from .progress import Progress
            gate['overlaps'], gate['overlaps_refused'], _beyond, \
                gate['overlaps_prefilter'], gate['overlaps_undecided'] = _overlap_gate(
                    self.engine, rule_mode, final, judge,
                    functools.partial(judge_verdicts, processes=judge_processes,
                                      warn_s=judge_warn_s, fail_s=judge_fail_s),
                    max_source=cell_source_length,
                    prog=Progress(verbose, prefix='  [gate] '),
                    operator_max_length=operator_max_length, literals=_literals,
                    prefilter=(_prefilter_reading(
                        self.engine, X_data if X_confirm is None
                        else np.vstack([X_data, X_confirm]), dummy_variables, rtol, atol)
                        if rule_mode == 'default' else None),
                    undecided=_undecided_reading(self.engine, dummy_variables, node_budget))
            gate['overlaps_beyond_cell'] = len(_beyond)
            # THE COVERAGE GATE on what ships (permissive includes strict, expected empty): every
            # rule of the strict cell the file was offered is covered by permissive's answer,
            # recorded, not dropped; `verify-mine` fails on a file that misses one.
            if offer_final_rules and rule_mode == 'permissive' and cells is not None \
                    and ('default', out_path) in cells:
                gate['covers_strict'] = _uncovered_strict_rules(self.engine,
                                                                cells[('default', out_path)])
            for lane_outcomes, lane_trail, lane_watch in _lanes:
                if lane_watch:
                    _reconcile_proposal_census(
                        lane_outcomes, lane_trail, lane_watch, _drops, final, dummy_variables)
            if prov is not None and _offered_trail is not None:
                # Every offered rule that did not read `already_covered` (those are the rest
                # of the pinned files): what entered, what was refused and where.
                prov['offered']['trail'] = [e for e in _offered_trail
                                            if e['verdict'] != 'already_covered']
            if verbose:
                print(f'Final gate ({file_mode}): {len(gate["unlicensed"])} unlicensed, '
                      f'{len(gate["preempted"])} preempted, {len(gate["dead"])} dead, '
                      f'{len(gate["overlaps"])} unjoined overlaps '
                      f'({len(gate["overlaps_refused"])} more refused: '
                      f'{_overlap_refusal_counts(gate["overlaps_refused"])}, '
                      f'{len(gate["overlaps_undecided"])} left undecided by the mint, '
                      f'{len(gate["overlaps_prefilter"])} left by the prefilter, '
                      f'{gate["overlaps_beyond_cell"]} beyond the cell), '
                      + (f'{len(gate["covers_strict"])} strict rules not covered, '
                         if 'covers_strict' in gate else '')
                      + f'{len(final)} rules')
                # THE SOURCES THE JUDGE LOOP GAVE UP ON (`_JUDGE_ROUNDS_MAX`), the file's whole
                # list in one place: each is a source the scan and the acceptance disagree about,
                # and a true target ranked past the cap would be lost there
                given = (prov or {}).get('given_up') or []
                print(f'Given up ({file_mode}): {len(given)} sources at the cap of '
                      f'{_JUDGE_ROUNDS_MAX} refusals'
                      + ''.join(f'\n  {" ".join(g["source"])} (length {g["length"]}, {g["stage"]}, '
                                f'{len(g["refused"])} refused)' for g in given))
            # FINALIZATION FAILS ON AN OFFENDER, naming it, and drops nothing: every rule was
            # decided where the mine first considered it, so a rule of the file that would fail a
            # gate is a defect of the mine. Nothing is written; the checkpoint stays. (A mine run
            # with its gates off, `symbolic_gate=False`, neither accepts its seeds nor checks.)
            if symbolic_gate and not interrupted():
                offenders = {'unlicensed': gate['unlicensed'], 'preempted': gate['preempted'],
                             'dead': gate['dead'], **_rule_gates(self.engine, rule_mode, final)}
                offenders = {name: found for name, found in offenders.items() if found}
                if offenders:
                    raise RuntimeError(
                        f'the {file_mode} file holds rules that fail a gate, which the mine '
                        f'refuses where it first considers a rule: '
                        + '; '.join(f'{name}: {found[:3]}' for name, found in offenders.items()))
            if out_path is not None:
                _path = _mode_paths(out_path)[file_mode]
                with open(_path, 'w') as file:
                    json.dump([[list(lhs), list(rhs)] for lhs, rhs in final], file, indent=4)
                if prov is not None:
                    prov['mode'] = file_mode
                    # How this file's mine accepted a pick: its tolerances, whether a near
                    # miss is re-judged at high precision (every mode but strict) and the gate
                    # that admits it, the judged tiers the file may hold, and the judge.
                    _rescue = rule_mode != 'default'
                    prov['acceptance'] = {
                        'rtol': (prov.get('params') or {}).get('rtol'),
                        'atol': (prov.get('params') or {}).get('atol'),
                        'rescue': _rescue,
                        'near_miss_frac': _near_miss_frac() if _rescue else None,
                        'tiers': sorted(_mode_tiers(rule_mode)),
                        'judge_digest': _judge_digest(),
                    }
                    prov['gates'] = {'unlicensed': gate['unlicensed'],
                                     'preempted': gate['preempted'],
                                     'dead': gate['dead'],
                                     'overlaps': gate['overlaps'],
                                     'overlaps_refused': gate['overlaps_refused'],
                                     'overlaps_prefilter': gate['overlaps_prefilter'],
                                     'overlaps_undecided': gate['overlaps_undecided'],
                                     'overlaps_beyond_cell': gate['overlaps_beyond_cell'],
                                     **({'covers_strict': gate['covers_strict']}
                                        if 'covers_strict' in gate else {}),
                                     'file': os.path.basename(_path)}
                    # A rerun of this mine reuses the file as it is (`_finished_cell`).
                    prov['resume'] = {'key': checkpoint_fp, 'rules_sha256': _rules_sha256(final)}
                    # What each rule's verdict rests on in this mode: proved by an exact
                    # route, or held on the judge's points alone.
                    if not interrupted():
                        prov['basis'] = _basis_record(judge_bases(
                            final, _file_mode(rule_mode), processes=judge_processes,
                            warn_s=judge_warn_s, fail_s=judge_fail_s))
                # An interrupted mine still writes what it has, but it is NOT final: the
                # lengths after the interrupt were never mined and the proposal channel,
                # the gates and sort promotion above were skipped. The sidecar says so.
                _complete = not interrupted()
                self._write_provenance(
                    _path,
                    None if prov is None else dict(
                        prov, measure=self.engine._measure_fingerprint(file_mode)),
                    final, final=_complete, interrupted=not _complete)
                if _complete and out_path == output_file and os.path.exists(_path + '.checkpoint.json'):
                    os.remove(_path + '.checkpoint.json')
            # The run's own cell (never a snapshot), written to disk or not: the next mode
            # mines beside it and the engine ends holding it.
            if finals is not None and out_path == output_file:
                finals[rule_mode] = [(tuple(lhs), tuple(rhs)) for lhs, rhs in final]
            if cells is not None:
                cells[(rule_mode, out_path)] = [(tuple(lhs), tuple(rhs)) for lhs, rhs in final]
            return [(tuple(lhs), tuple(rhs)) for lhs, rhs in final]

        snapshot_at = dict(snapshot_at or {})

        # SOUNDNESS PROVENANCE, first half: every set switch (`env_overrides`; the node
        # budget is a parameter). Recorded up front so interrupted mines carry it.
        _ivl_baseline: tuple[int, ...] = _undecided(self.engine._core)
        if provenance is not None:
            provenance['soundness'] = {
                # EVERY set non-inert SIMPLIPY_* variable, raw: a default run
                # records {}, any override is visible verbatim.
                'env_overrides': env_overrides(),
                'interval_undecided': None,  # filled at finalize (deltas over this mine)
                'ac_classes': None,  # filled per length as the climb proceeds
            }

        # Per-length AC-class census, recorded in the sidecar: how many enumerated
        # spellings collapsed to how many canonical classes. An artifact states what it
        # actually mined, and under representative-only certification that is CLASSES.
        ac_classes_per_length: dict[int, dict[str, int]] = {}

        # Sources: lengths up to max_source_pattern_length only (`construct_expressions`
        # over-produces a tail of longer expressions beyond the documented contract).
        # RESUME FROM DISK FIRST: a checkpoint of THIS mine (same parameters, same mode)
        # restores the licensed rules, the per-length record and the judge's memo, and the
        # climb continues after the last completed length.
        per_length: dict[int, dict] = {}
        judged: dict = {}
        # Everything the length loop's state is a function of: the parameters, the mode, the
        # code, the operator table, the evaluation data (its content, explicit or seeded),
        # the numeric environment that evaluates it, the universe, the starting sets and the
        # proposal batch (its sha256, None for none: a resume under another batch would
        # certify the new batch while the restored record pins the old one).
        _environment = {k: v for k, v in ((provenance or {}).get('environment') or {}).items()
                        if k != 'platform'}
        checkpoint_fp = hashlib.sha256(json.dumps(
            {'params': (provenance or {}).get('params'), 'rule_mode': rule_mode,
             'proposals': ((provenance or {}).get('proposals') or {}).get('sha256'),
             'code': code_digest(),
             'operators': self.engine._operators_config,
             'X': hashlib.sha256(np.ascontiguousarray(X_data).tobytes()).hexdigest(),
             'X_confirm': (None if X_confirm is None else hashlib.sha256(
                 np.ascontiguousarray(X_confirm).tobytes()).hexdigest()),
             'environment': _environment,
             'env_overrides': env_overrides(),
             'universe': {str(k): len(v) for k, v in sorted(expressions_of_length.items())},
             'initial': [[list(lhs), list(rhs)] for lhs, rhs in rules],
             'other_sets': [getattr(self.engine, _RULES_ATTR[m]) for m, _ in _MINE_MODES
                            if m != rule_mode]},
            sort_keys=True, default=str).encode()).hexdigest()
        # RESUME FROM DISK FIRST, A FINISHED MODE: a file this mine already finished -- its
        # sidecar records this mine's key and the file's sha256 -- is taken as it is, with
        # every ladder cell the climb wrote, and nothing is mined again. So a crash in a
        # later mode costs only that mode; another mine, or an edited file, mines anew.
        if out_file is not None:
            cell_files: dict[str | None, str] = {output_file: out_file}
            cell_files.update({snapshot_at[length]: _mode_paths(snapshot_at[length])[file_mode]
                               for length in snapshot_at if length < max_source_pattern_length})
            done: dict[str | None, list] = {}
            for cell, path in cell_files.items():
                found = _finished_cell(path, checkpoint_fp)
                if found is None:
                    break
                done[cell] = found
            else:
                self._install(rule_mode, done[output_file])
                if finals is not None:
                    finals[rule_mode] = done[output_file]
                if cells is not None:
                    for cell, found_rules in done.items():
                        cells[(rule_mode, cell)] = found_rules
                if verbose:
                    print(f'=== the {file_mode} file is finished: reusing {out_file}')
                return 'reused'
        resumed_at = 0
        # A judge loop stopped after a round (`split_loop`): the split length's state, whose
        # pending re-scans run in shards, in a merge of them, or on a plain resume.
        pending_loop: dict | None = None
        # A shard may read its checkpoint from elsewhere (`checkpoint_file`); it writes none.
        ckpt_path = (checkpoint_file if shard is not None and checkpoint_file is not None
                     else None if out_file is None else out_file + '.checkpoint.json')
        if ckpt_path is not None and os.path.exists(ckpt_path):
            with open(ckpt_path) as file:
                ckpt = json.load(file)
            if ckpt.get('fingerprint') != checkpoint_fp:
                # A checkpoint of ANOTHER mine -- other parameters, mode, operators, data,
                # numeric environment, universe, starting sets, or code (the compiled core or
                # the package's sources) -- is never resumed and never silently overwritten.
                raise RuntimeError(
                    f"'{ckpt_path}' was written by a different mine (its "
                    f"parameters, mode, operators, data, numeric environment, universe, "
                    f"starting rules or code differ); remove it to mine from the start")
            else:
                resumed_at = ckpt['completed_length']
                # the miss counters of the lengths before count in this mine's record
                _ivl_baseline = tuple(base - before for base, before in zip(
                    _ivl_baseline, ckpt.get('interval_undecided') or (0, 0, 0, 0)))
                rules = [(tuple(lhs), tuple(rhs)) for lhs, rhs in ckpt['rules']]
                per_length = {int(k): v for k, v in ckpt['per_length'].items()}
                ac_classes_per_length.update({k: {'enumerated': v['enumerated'],
                                                  'classes': v['classes']}
                                              for k, v in per_length.items()})
                judged = {(tuple(lhs), tuple(rhs)): tier for lhs, rhs, tier in ckpt['judged']}
                if ckpt.get('loop') is not None:
                    pending_loop = _loop_from_record(ckpt['loop'])
                # The ladder cells this mine finished before the checkpoint are not mined
                # again: each is taken as it is, as a finished file is, so the next mode is
                # offered it (`offer_final_rules`) as when the mine ran through.
                if cells is not None:
                    for length, cell in sorted(snapshot_at.items()):
                        finished = (_finished_cell(_mode_paths(cell)[file_mode], checkpoint_fp)
                                    if length <= resumed_at else None)
                        if finished is not None:
                            cells[(rule_mode, cell)] = finished
                if provenance is not None:
                    # The mine began where and when the checkpoint says (its `created` and
                    # `host`); this run is recorded as a resume of it, not as its origin.
                    import platform
                    provenance.update(ckpt['provenance'])
                    provenance['resumed'] = list(provenance.get('resumed') or []) + [
                        {'host': platform.node(), 'at': time.strftime('%Y-%m-%d %H:%M:%S %z'),
                         'after_length': resumed_at,
                         **({} if pending_loop is None else
                            {'after_round': pending_loop['rounds']})}]
                if verbose:
                    print(f'=== resuming the {file_mode} mine after length {resumed_at}'
                          + ('' if pending_loop is None else
                             f", judge round {pending_loop['rounds']} of length "
                             f"{resumed_at + 1}"))

        def _checkpoint(completed_length: int, completed_rules: list,
                        loop: dict | None = None) -> None:
            """THE RESUME POINT, never under the final filename: the rules file and its sidecar
            are written once, by `_finalize`, and a crash leaves only this. The judge's memo
            is written whole, so a resume re-judges nothing; ``loop`` is the state of a judge
            loop stopped after a round of the next length (`_loop_record`). Written to a
            temporary file and moved into place, so a crash leaves the last one whole."""
            if out_file is None:
                return
            path = out_file + '.checkpoint.json'
            with open(path + '.tmp', 'w') as file:
                json.dump({'fingerprint': checkpoint_fp, 'completed_length': completed_length,
                           'rules': [[list(lhs), list(rhs)] for lhs, rhs in completed_rules],
                           'per_length': {str(k): v for k, v in per_length.items()},
                           'judged': [[list(lhs), list(rhs), tier]
                                      for (lhs, rhs), tier in judged.items()],
                           'interval_undecided': [now - base for now, base in zip(
                               _undecided(self.engine._core), _ivl_baseline)],
                           'provenance': provenance,
                           **({} if loop is None else
                              {'loop': _loop_record(loop, completed_length + 1)})},
                          file, default=str)
            os.replace(path + '.tmp', path)

        # THE SEEDS GO THROUGH THE SAME ACCEPTANCE (`_refusals`): a rule the mine starts from is a
        # rule it considers, so one the mode does not license, whose served entries it does not
        # hold, or that does not fire beside the other seeds, is refused here and never written
        # (a continuation mine seeded with `asin(1) -> acos(0)`, true and refused by the ground
        # composite policy, starts without it). A resumed mine's rules were accepted already.
        if rules and not resumed_at and symbolic_gate:
            given = list(rules)
            self._install(rule_mode, given)
            refused = self._refusals(given, rule_mode, judge, judged, context=given)
            rules = [rule for k, rule in enumerate(given) if k not in refused]
            self._install(rule_mode, rules)
            if verbose and refused:
                print(f'Seeds: {len(refused)} of {len(given)} refused at acceptance')
            if provenance is not None:
                provenance['seeds'] = {
                    'given': len(given),
                    'refused': [[list(given[k][0]), list(given[k][1]), why]
                                for k, why in sorted(refused.items())]}
        # A SHARDED LENGTH is the one after the checkpoint: its shards scan from it, and its
        # merge resumes from it.
        split_length = resumed_at + 1
        if (shard is not None or merge is not None or split_loop) and not (
                resumed_at and split_length <= max_source_pattern_length):
            raise RuntimeError(
                f'a shard, a merge or a split judge loop continues a mine from the checkpoint of '
                f'the length before the split, and the {file_mode} mine has '
                + (f'none at {ckpt_path!r}' if not resumed_at else
                   f'completed every length ({resumed_at})')
                + '; mine to the length before with stop_after_length first')
        completed = resumed_at
        for length in sorted(k for k in list(expressions_of_length) if k <= max_source_pattern_length):
            if interrupted():
                break
            if length <= resumed_at:
                continue
            # The mark is this mode's serve answer under ITS rules so far.
            self._install(rule_mode, rules)
            # CERTIFY THE CANONICAL REPRESENTATIVE ONLY.
            #
            # Certification runs in float64 on whichever spelling was enumerated, and AC says all
            # regroupings of `a*b*c` are ONE expression while float64 says they are not --
            # `(1e200*1e200)/1e200` is inf, `1e200*(1e200/1e200)` is 1e200. So a class could
            # certify or not depending on association, which is what the 13 rules lost to
            # evaluation order were. Mining one representative per class makes certification a
            # function of the CLASS, so AC-dedup is sound by construction and every member
            # gets an identical budget -- skipping a duplicate cannot lose a rule the skipped
            # spelling would have reached.
            #
            # `ac_canonical_key` IS the loader's key: two sources share it iff the loader
            # builds the same internal pattern from them, so a skipped spelling is served by
            # the representative's rule rather than going unserved. An unparseable source has
            # no class and is mined on its own.
            # The mode's CANONICAL PROJECTION of each class is its source (one per class,
            # atomic ones dropped): what is certified is what is written.
            _raw_sources = [list(expression) for expression in sorted(expressions_of_length[length])]
            sources = self.engine._core.mine_sources(_raw_sources, rule_mode=rule_mode)
            n_ac_classed = len(_raw_sources) - len(sources)
            if verbose and n_ac_classed:
                print(f'Length {length}: {len(_raw_sources):,} sources -> {len(sources):,} AC classes '
                      f'({n_ac_classed:,} duplicate spellings skipped)')
            ac_classes_per_length[length] = {'enumerated': len(_raw_sources),
                                             'classes': len(sources)}
            if provenance is not None:
                provenance['ac_classes'] = {str(k): v for k, v in ac_classes_per_length.items()}
            del _raw_sources
            n_sources = len(sources)
            # Release this length's source UNIVERSE as soon as it has been linearised (the
            # caller passes each mode its own view of the universe).
            del expressions_of_length[length]
            # Per-length seed block: lengths are spaced by 2^40 (far above any per-length
            # source count) so the per-source streams (seed + index) never collide.
            # Stage 2 runs inside the scan: an unconfirmed pick yields to the next candidate.
            confirm_kwargs = self._confirm_kwargs(X_confirm, X_data, min_informative,
                                                  confirm_seed + (length << 40))

            def mine(batch: list, indices: Any, exclusions: Any, _length: int = length) -> list:
                return self.engine._core.mine_one_length(
                    batch, library, max_target_pattern_length,
                    constants_fit_challenges, constants_fit_retries,
                    mine_seed + (_length << 40), rtol, atol, min_informative,
                    relaxed_kruskal, rule_mode=rule_mode, indices=indices,
                    exclusions=exclusions, node_budget=node_budget, **confirm_kwargs)

            _t0 = time.monotonic()
            # A judge loop stopped after a round of this length (`split_loop`) goes on here.
            _pending = pending_loop if length == split_length else None
            if shard is not None and length == split_length:
                # this shard's scan -- of the length's sources, or of the pending round's -- is
                # written beside the mode's file; the mine goes on in the merge
                record = self._mine_shard(sources, mine, shard, length, rule_mode, judge, judged,
                                          dummy_variables, verbose, loop=_pending)
                assert out_file is not None
                _round = None if _pending is None else _pending['rounds'] + 1
                path = _shard_path(out_file, length, *shard, round_=_round)
                with open(path + '.tmp', 'w') as file:
                    json.dump({'format': _SHARD_FORMAT, 'fingerprint': checkpoint_fp,
                               'mode': file_mode, 'length': length, 'round': _round,
                               'request': None if _pending is None else _rescan_request(_pending),
                               'shard': shard[0], 'shards': shard[1], 'sources': n_sources,
                               **record}, file)
                os.replace(path + '.tmp', path)
                if verbose:
                    print(f'=== shard {shard[0]} of {shard[1]} of length {length}'
                          + ('' if _round is None else f', judge round {_round}')
                          + f' ({file_mode}): {record["scanned"]:,} sources scanned in '
                          f'{record["scan_s"]} s, {len(record["picks"]):,} picks -> {path}')
                return 'stopped'
            _judge = judge
            _state: dict | None = None
            if merge is not None and length == split_length:
                # the merge: the shards' picks are this length's first scan, or the pending
                # round's re-scans, and the judge loop runs on from them as it does after a scan
                # of every source
                assert out_file is not None
                _picks, _tiers, _misses, _scanned, _n_shards = _read_shards(
                    merge, out_file, length, checkpoint_fp, file_mode, n_sources, loop=_pending)
                _ivl_baseline = tuple(base - scan for base, scan in zip(_ivl_baseline, _scanned))
                if provenance is not None and provenance.get('resumed'):
                    provenance['resumed'][-1]['merged'] = {
                        'length': length, 'shards': _n_shards,
                        **({} if _pending is None else {'round': _pending['rounds'] + 1})}
                if verbose:
                    print(f'=== merging {_n_shards} shards of length {length}'
                          + ('' if _pending is None else f", judge round {_pending['rounds'] + 1}")
                          + f' ({file_mode}): {len(_picks):,} picks')
                _judge = _judge_from_shards(judge, _tiers, _misses, judge_processes)
                if _pending is None:
                    _state = self._new_loop(_picks)
                else:
                    _state = self._rescanned(_pending, _picks)
            elif _pending is not None:
                # a plain resume re-scans the pending round here
                _state = self._rescanned(_pending, self._mine_tier_with_progress(
                    length, len(_pending['again']),
                    lambda: self._rescan(_pending, sources, mine), verbose))
            elif split_loop and length == split_length:
                _state = self._new_loop(self._mine_tier_with_progress(
                    length, len(sources), lambda: self._scan_length(sources, mine), verbose))
            if _state is None:
                found, _loop = self._mine_tier_with_progress(
                    length, len(sources),
                    lambda: self._mine_length(sources, mine, rule_mode, judge, judged,
                                              dummy_variables),
                    verbose)
            else:
                _loop_state = _state
                if self._run_loop(_loop_state, sources, mine, rule_mode, _judge, judged,
                                  dummy_variables, split=split_loop and length == split_length):
                    # THE ROUND IS THE RESUME POINT: its re-scans run in shards and a merge,
                    # or on a plain resume
                    _checkpoint(completed, rules, loop=_loop_state)
                    if verbose:
                        print(f"=== judge round {_loop_state['rounds']} of length {length} "
                              f"({file_mode}) leaves {len(_loop_state['again']):,} sources to "
                              f"re-scan: shard round {_loop_state['rounds'] + 1} and merge it, "
                              f"or resume to re-scan them here")
                    return 'stopped'
                found, _loop = self._loop_outcome(_loop_state, sources, rule_mode, _judge,
                                                  judged, dummy_variables)
            # A SOURCE GIVEN UP ON gets no rule; the incident is recorded and the mine goes on.
            for incident in _loop['given_up']:
                _given_up({'mode': file_mode, 'length': length, 'stage': 'scan', **incident},
                          provenance)
            # GATED BEFORE INSTALLED (miner.md 2.7): only licensed picks join the set the next
            # length's marks are computed against, so a rule the judge refuses never prunes a
            # longer source.
            _shadowed: list = []
            _folded: list = []
            if found:
                _offered = rules + [(tuple(lhs), tuple(rhs)) for lhs, rhs in found]
                rules = deduplicate_rules(_offered, dummy_variables, verbose=verbose,
                                          engine=self.engine, rule_mode=_file_mode(rule_mode))
                # THE LENGTH'S MERGE: a pick whose identity the fold left out (a canonical twin
                # of a kept rule) is recorded, as every stage's drop is
                _kept = {_rule_identity(lhs, rhs, dummy_variables) for lhs, rhs in rules}
                _folded = list({_rule_identity(lhs, rhs, dummy_variables): [list(lhs), list(rhs)]
                                for lhs, rhs in _offered
                                if _rule_identity(lhs, rhs, dummy_variables)
                                not in _kept}.values())
                rules, _shadowed = self._deshadow(rule_mode, rules)
            per_length[length] = {**ac_classes_per_length[length], 'picks': len(found),
                                  'judge_rounds': _loop['judge_rounds'],
                                  'excluded': _loop['excluded'],
                                  'twin_shadowed': [[list(lhs), list(rhs)]
                                                    for lhs, rhs in _shadowed],
                                  'folded': _folded,
                                  # THE SCAN'S OWN OUTCOME: every source it picked a target for,
                                  # after the judge loop; a source of the length absent here had
                                  # no candidate below its mark that the mint accepted
                                  'picked': [[list(src), list(tgt)] for src, tgt in found],
                                  # the sources given up on (each recorded in `given_up`)
                                  'given_up': len(_loop['given_up']),
                                  'total': len(rules),
                                  'wall_s': round(time.monotonic() - _t0, 3)}
            if provenance is not None:
                provenance['per_length'] = {str(k): v for k, v in per_length.items()}
            if verbose:
                print(f'Length {length}: {n_sources:,} sources, {len(found):,} new rules '
                      f'({_loop["judge_rounds"]} judge rounds, {len(_loop["excluded"])} excluded, '
                      f'{len(_shadowed)} twin-shadowed, {len(_loop["given_up"])} given up), '
                      f'{len(rules):,} total')
            self._write_provenance(None, provenance, rules, completed_length=length)
            completed = length
            # LADDER SNAPSHOT: finishing this length also finishes the shorter cell
            # (length, max_target_pattern_length) of the same ladder. Emit it as a completed
            # artifact, then restore the RAW state and keep climbing -- the taller cell must
            # continue from the un-pruned, un-promoted mine, which is exactly what a one-shot
            # run of it does.
            if length in snapshot_at and length < max_source_pattern_length:
                if verbose:
                    print(f'--- ladder snapshot: cell ({length},{max_target_pattern_length})'
                          f' -> {snapshot_at[length]}')
                _finalize(list(rules), snapshot_at[length],
                          self._snapshot_provenance(provenance, length, max_source_pattern_length),
                          cell_source_length=length)
                # `_finalize` prunes/promotes the engine's own rule state; put the raw mine back.
                self._install(rule_mode, rules)
            # THE RESUME POINT is after the length's snapshot: a resume then carries the miss
            # counters and the judge's memo of the snapshot's finalization, as the run that goes
            # on holds them, and a crash inside the snapshot mines the length and its cell again.
            _checkpoint(completed, rules)
            if length == stop_after_length:
                if verbose:
                    print(f'=== the {file_mode} mine stops after length {length}: its checkpoint '
                          f'is the resume point (a split of the next length starts from it)')
                return 'stopped'

        _finalize(rules, output_file, provenance)
        return 'final'

    @staticmethod
    def _snapshot_provenance(provenance: dict | None, length: int, climb_max: int) -> dict | None:
        """Provenance for a LADDER SNAPSHOT -- the sidecar of cell ``(length, j)`` as emitted
        mid-climb by a taller mine (see ``snapshot_at`` in :meth:`find_rules`).

        The rule set is identical to a one-shot mine of the cell, so ``params`` describes the
        CELL rather than the climb (and the universe census is trimmed to the lengths this
        cell actually covers -- it must not claim to have sampled a length above its own).
        But the sidecar also states plainly that it came from a climb: an artifact may never
        overstate how it was produced.
        """
        if provenance is None:
            return None
        prov = deepcopy(provenance)
        prov['params']['max_source_pattern_length'] = length
        prov['universe'] = {k: v for k, v in prov.get('universe', {}).items() if int(k) <= length}
        prov['ladder_snapshot'] = {
            'emitted_at_source_length': length,
            'climb_max_source_pattern_length': climb_max,
            'equivalence': 'Lengths are mined shortest-first and the per-source seed is '
                           'mine_seed + (length << 40). Every bound the search applies is a '
                           'function of the SOURCE and the candidate alone: the candidate library '
                           'is bounded by max_target_pattern_length, a candidate is priced in the '
                           "mode's certified reading (mine_price), acceptance requires the target "
                           "to be ordered below the source's mark (the mode's serve ordering), and "
                           'certification is per canonical source class. None of '
                           'them reads how far the climb continues, so this prefix equals a '
                           'one-shot mine of this cell.',
        }
        return prov

    @staticmethod
    def _write_provenance(output_file: str | None, provenance: dict | None, rules: list,
                          completed_length: int | None = None, final: bool = False,
                          interrupted: bool = False) -> None:
        """Write/refresh the mined artifact's PROVENANCE sidecar (`<output>.provenance.json`).

        The rules.json format is a bare list (the engine loads it directly), so provenance
        lives beside it: parameters, seeds, X spec, universe coverage (filled by
        :meth:`find_rules`) plus rolling progress and the final rule census. A mine is
        reproducible from the sidecar alone unless X was passed as an explicit array
        (recorded by content hash in that case). An interrupted mine's sidecar carries
        ``final: False`` and ``interrupted: True``. ``output_file=None`` records the progress
        in ``provenance`` without writing (the climb's checkpoint carries it).
        """
        if provenance is None:
            return
        import time as _time
        by_len: dict[str, int] = {}
        for lhs, _ in rules:
            by_len[str(len(lhs))] = by_len.get(str(len(lhs)), 0) + 1
        provenance['progress'] = {
            'updated': _time.strftime('%Y-%m-%d %H:%M:%S %z'),
            # A finalize write passes no length and keeps the one the climb recorded.
            'last_completed_source_length': completed_length if completed_length is not None
            else provenance.get('progress', {}).get('last_completed_source_length'),
            'final': final,
            'rules_total': len(rules),
            'rules_by_lhs_length': dict(sorted(by_len.items(), key=lambda x: int(x[0]))),
        }
        if interrupted:
            provenance['progress']['interrupted'] = True
        if output_file is None:
            return
        with open(output_file + '.provenance.json', 'w') as file:
            json.dump(provenance, file, indent=2)

    def _build_source_universe(
            self,
            leaf_nodes: list[str],
            non_leaf_nodes: dict[str, int],
            max_source_pattern_length: int,
            verbose: bool,
            operator_max_length: dict | None = None) -> _Universe:
        """Phase 1 of :meth:`find_rules`: build the per-length source/candidate universe
        (``_universe``, under the per-length operator set ``operator_max_length``).

        COMPLETE bottom-up DP enumeration per length: enumeration must SATURATE each
        length, not merely reach it (a pass-based closure that stops once
        ``max_source_pattern_length`` is reached silently misses whole expression
        families).

        Returns ``(expressions_of_length, counts)``: the enumerated universe per
        length, and the complete-universe count DP (two paths, one truth: they agree at every
        length, or the build raises).
        """
        if verbose:
            print(f"Phase 1: enumerating all expressions up to length {max_source_pattern_length}")
        return _universe(leaf_nodes, non_leaf_nodes, max_source_pattern_length,
                         operator_max_length)

    def _build_mine_provenance(
            self, *,
            X: np.ndarray | int | None,
            X_data: np.ndarray,
            counts: dict[int, int],
            expressions_of_length: dict[int, set[tuple[str, ...]]],
            max_source_pattern_length: int,
            max_target_pattern_length: int | None,
            dummy_variables: list[str],
            extra_internal_terms: list[str],
            constants_fit_challenges: int,
            constants_fit_retries: int,
            rtol: float,
            atol: float,
            min_informative: int,
            seed: int | None,
            mine_seed: int,
            confirm_seed: int,
            confirm: bool,
            relaxed_kruskal: bool,
            prune: bool | str,
            reset_rules: bool,
            interval_node_budget: int | None,
            judge_warn_s: float = JUDGE_WARN_S,
            judge_fail_s: float = JUDGE_FAIL_S,
            offer_final_rules: bool = True,
            operator_max_length: dict | None = None,
            promote_sorts: bool = True,
            symbolic_gate: bool = True) -> dict:
        """Assemble the mined artifact's PROVENANCE record: the mine must
        be reproducible from its sidecar alone. Everything that determines the mine is
        recorded: parameters, seeds, the X specification (seed-derived, or content-hashed
        when an explicit array was passed -- the one case a seed cannot reproduce), universe
        counts and coverage. Written beside the rules by :meth:`_write_provenance`.
        """
        import hashlib
        import platform
        import time as _time
        from simplipy import __version__ as _simplipy_version
        from simplipy.compat import requires_simplipy_specifier
        try:
            from simplipy import _core as _core_mod
            _core_build = getattr(_core_mod, '__build__', None)
        except ImportError:
            _core_build = None
        if X is None or isinstance(X, int):
            x_spec: dict = {'rows': int(X_data.shape[0]), 'cols': int(X_data.shape[1]),
                            'source': 'seeded_mixture (_mining_sample_x from `seed`)'}
        else:
            x_spec = {'rows': int(X_data.shape[0]), 'cols': int(X_data.shape[1]),
                      'source': 'explicit_array (NOT reproducible from `seed`)',
                      'sha256': hashlib.sha256(np.ascontiguousarray(X_data).tobytes()).hexdigest()}

        # The numeric stack that minted the artifact is
        # part of its identity. scipy's PRESENCE alone changes mined output
        # (a promotion reads PROMOTE with scipy, NO-WITNESS without -- now
        # a hard error, but the VERSION still matters); the host libm decides real rules
        # (acj-4-3, mined on glibc 2.39, holds `cosh(acosh(k)) -> k` for k = 5, 8, e and pi,
        # which glibc 2.43 folds itself; libm resolves at runtime, so no wheel pin can
        # carry this). The
        # "reproducible from the sidecar alone" claim holds AT THE RECORDED
        # ENVIRONMENT; this block is what makes that qualification checkable.
        def _pkg_version(name: str) -> str | None:
            try:
                from importlib.metadata import version
                return version(name)
            except Exception:
                return None
        environment = {
            'python': platform.python_version(),
            'platform': platform.platform(),
            'machine': platform.machine(),
            'libc': '-'.join(v for v in platform.libc_ver() if v) or None,
            'numpy': _pkg_version('numpy'),
            'scipy': _pkg_version('scipy'),
            'mpmath': _pkg_version('mpmath'),
            'libm_fingerprint': self.engine.libm_fingerprint(),
        }
        return {
            'created': _time.strftime('%Y-%m-%d %H:%M:%S %z'),
            'host': platform.node(),
            'simplipy_version': _simplipy_version,
            # The versions that serve these rules (simplipy.compat): the published
            # config carries this value as its `requires_simplipy` key.
            'requires_simplipy': requires_simplipy_specifier(_simplipy_version),
            'core_build': _core_build,
            # The code that minted the file: the compiled core's and the package's digests.
            'code_digest': code_digest(),
            'environment': environment,
            'measure': self.engine._measure_fingerprint(),
            'params': {
                'max_source_pattern_length': max_source_pattern_length,
                'max_target_pattern_length': max_target_pattern_length,
                'dummy_variables': list(dummy_variables),
                'extra_internal_terms': list(extra_internal_terms),
                'constants_fit_challenges': constants_fit_challenges,
                'constants_fit_retries': constants_fit_retries,
                'rtol': rtol, 'atol': atol, 'min_informative': min_informative,
                'seed': seed, 'mine_seed': mine_seed, 'confirm_seed': confirm_seed,
                'confirm': confirm,
                'relaxed_kruskal': relaxed_kruskal,
                'prune': prune, 'reset_rules': reset_rules,
                'interval_node_budget': interval_node_budget,
                'judge_warn_s': judge_warn_s, 'judge_fail_s': judge_fail_s,
                'offer_final_rules': offer_final_rules,
                # the per-length operator set, normalized ({} for none): part of the
                # checkpoint's key through these parameters
                'operator_max_length': dict(operator_max_length or {}),
                # the stages that change the file (sort promotion, the symbolic gate): part
                # of the key too, so a rerun that changes one mines anew instead of reusing
                'promote_sorts': promote_sorts,
                'symbolic_gate': symbolic_gate,
            },
            'X': x_spec,
            'universe': {
                str(length): {
                    'complete_count': int(counts[length]),
                    'used': len(expressions_of_length[length]),
                    # An empty universe cell (e.g. even lengths under a binary-only
                    # alphabet) is vacuously covered: all zero of its expressions were used.
                    'coverage': (len(expressions_of_length[length]) / counts[length]
                                 if counts[length] else 1.0),
                } for length in sorted(expressions_of_length)
            },
            'operators': sorted(self.engine.operator_arity),
            # the operator table the mine read, family and slow included: verify-mine compares
            # the table it is given with it (`operators` gate)
            'operators_digest': _operators_digest(self.engine._operators_config),
            # the operators the universe holds at some length: the engine's, less those the
            # mine supports and does not mine (bounded at 0 in `operator_max_length`)
            'mined_operators': sorted(set(self.engine.operator_arity)
                                      - _unmined(operator_max_length)),
        }

    @staticmethod
    def _resolve_dummy_variables(
            dummy_variables: int | list[str] | None,
            *,
            default: Callable[[], list[str]]) -> list[str]:
        """Normalize a ``dummy_variables`` argument to a concrete variable-name list.

        ``None`` -> ``default()`` (each caller supplies its own policy: :meth:`find_rules`
        derives the count from ``max_source_pattern_length``, :meth:`certify_rules` collects
        the variables named in the proposed sources); an ``int`` -> ``['x0', ...]`` of that
        length; a list is passed through unchanged.
        """
        if dummy_variables is None:
            return default()
        if isinstance(dummy_variables, int):
            return [f'x{i}' for i in range(dummy_variables)]
        return dummy_variables

    def certify_rules(
            self,
            sources: list,
            targets: list | None = None,
            *,
            mode: 'Mode | str',
            max_target_pattern_length: int = 4,
            dummy_variables: int | list[str] | None = None,
            extra_internal_terms: list[str] | None = None,
            X: int | None = None,
            constants_fit_challenges: int = 16,
            constants_fit_retries: int = 16,
            rtol: float = 1e-9,
            atol: float = 1e-12,
            min_informative: int | None = None,
            seed: int | None = 42,
            verbose: bool = False,
            operator_max_length: dict | None = None) -> list[CertifiedRule]:
        """Certify externally proposed simplification rules with the mining gates, in ``mode``.

        For each proposed ``source`` expression this runs the exact certification chain
        the miner uses: validity check, then a shortest-first scan of the complete
        candidate library up to ``max_target_pattern_length`` with the engine's OWN
        result as the mark to beat -- only targets strictly below that mark in the
        serve-time reduction ordering are selectable (yielding a certified MINIMAL
        target) -- and re-verification on an independent, twice-as-wide evaluation
        matrix. If no library target exists and a parallel ``targets`` hint is given,
        the specific (source, target) pair is verified instead (against the same
        ordering mark) -- sound, but without a minimality certificate. A source the
        engine already reduces is still SEARCHED: coverage is decided by the search,
        never by the reduction alone (otherwise a canon respell would read as "covered" and
        silently discard a certifiable proposal).

        Intended for LLM- or human-proposed identities: proposals only ever ADD source
        expressions, and every accepted pair passes the same symbolic gate the mine
        runs (:func:`~simplipy.verify.verify_ruleset` with the precision-stability
        discriminator; KILLs dropped) -- so certified output is held to exactly the bar
        mined rules are.

        ``mode`` (``'strict'``, ``'permissive'`` or a :class:`~simplipy.Mode` member; no default)
        is the mode the chain runs in -- its serve answer is the mark, its canon reads the
        sources, its numerics accept -- and the mode whose tiers the symbolic gate keeps
        (``MODE_TIERS``): every returned rule is licensed there. Other parameters mirror
        :meth:`find_rules` (``operator_max_length`` bounds the candidate library as it bounds a
        mine's). The engine is not modified; returns a list of
        :class:`CertifiedRule` ``(source, target, certificate, mode, basis)``. Merge accepted
        rules into the set of the mode they were certified in, e.g.::

            rules = engine.certify_rules(proposals, hints, mode='strict')
            engine.simplification_rules = deduplicate_rules(
                engine.simplification_rules + [(r.source, r.target) for r in rules], dummies,
                engine=engine, rule_mode='strict')
            engine.compile_rules()
        """
        from .engine import _coerce_mode
        rule_mode = {file_mode: rm for rm, file_mode in _MINE_MODES}[_coerce_mode(mode).name]
        operator_max_length = _operator_max_length(operator_max_length, self.engine.operator_arity)
        sources = [tuple(str(t) for t in s) for s in sources]
        hint_list: list = list(targets) if targets is not None else [None] * len(sources)
        if len(hint_list) != len(sources):
            raise ValueError('targets must parallel sources')
        # One-miner-per-process is DOCTRINE, and this entry was found unguarded --
        # it runs the same certification machinery and mutates the same process-global
        # interval soundness counters the provenance sidecar records. Same lock, same
        # single-flight semantics, acquired after the cheap validation above (the
        # leak discipline) and released in the finally below.
        if not _MINE_LOCK.acquire(blocking=False):
            raise RuntimeError(
                "another find_rules mine is active in this process; certification is "
                "single-flight with mining (the interval soundness counters recorded "
                "in the provenance sidecar are process-global)")
        try:
            return self._certify_rules_locked(
                sources, hint_list, rule_mode, max_target_pattern_length, dummy_variables,
                extra_internal_terms, X, constants_fit_challenges,
                constants_fit_retries, rtol, atol, min_informative, seed, verbose,
                operator_max_length)
        finally:
            _MINE_LOCK.release()

    def _certify_rules_locked(
            self, sources: list, hint_list: list, rule_mode: str,
            max_target_pattern_length: int,
            dummy_variables: int | list[str] | None, extra_internal_terms: list[str] | None,
            X: int | None, constants_fit_challenges: int, constants_fit_retries: int,
            rtol: float, atol: float, min_informative: int | None, seed: int | None,
            verbose: bool, operator_max_length: dict) -> list[CertifiedRule]:
        dummy_variables = self._resolve_dummy_variables(
            dummy_variables,
            default=lambda: (sorted({t for s in sources for t in s
                                     if t.startswith('x') and t[1:].isdigit()},
                                    key=lambda v: int(v[1:])) or ['x0']))
        extra_internal_terms = extra_internal_terms or []

        _rng = np.random.default_rng(seed)
        X_data = self._mining_sample_x(X or 1024, len(dummy_variables), _rng)
        X_confirm = self._mining_sample_x(2 * X_data.shape[0], len(dummy_variables), _rng)
        mine_seed = int(_rng.integers(2 ** 62))
        confirm_seed = int(_rng.integers(2 ** 62))
        if min_informative is None:
            # Floor at 1 (mirrors the rust FFI default `(n_rows/8).max(1)`): a small X
            # (< 8 rows) must never yield 0, which would disable the evidence gate and
            # re-admit the vacuous all-NaN/inf accepts it exists to kill.
            min_informative = max(X_data.shape[0] // 8, 1)

        leaf_nodes = list(dummy_variables) + [t for t in extra_internal_terms
                                              if t not in dummy_variables]
        if '<constant>' not in leaf_nodes:
            leaf_nodes.append('<constant>')
        non_leaf_nodes = dict(sorted(self.engine.operator_arity.items(), key=lambda x: x[1]))
        expressions, _ = _universe(leaf_nodes, non_leaf_nodes, max_target_pattern_length,
                                   operator_max_length)
        candidates = [list(expression)
                      for length in sorted(expressions)
                      for expression in sorted(expressions[length])]
        library = self.engine._core.build_candidate_library(
            candidates, list(dummy_variables), X_data.flatten(order='C').tolist(),
            X_data.shape[0], rule_mode=rule_mode)
        if verbose:
            print(f'Candidate library: {library.n_candidates:,} candidates '
                  f'({library.n_filtered:,} var-free filtered)')

        vocabulary = set(leaf_nodes) | (set(self.engine.operator_arity)
                                        - _unmined(operator_max_length))
        certified: list = []
        fit = dict(challenges=constants_fit_challenges, retries=constants_fit_retries,
                   rtol=rtol, atol=atol, min_informative=min_informative)
        for index, (source, hint) in enumerate(zip(sources, hint_list)):
            if not _tokens_in_vocabulary(source, vocabulary) or not self.engine.is_valid(list(source)):
                continue
            # The engine's own result is the MARK TO BEAT, never a reason to skip:
            # a source canon merely RESPELLS shorter used to read as
            # "already covered" and was never searched, losing e.g.
            # exp(t)*exp(t) -> exp(t+t) forever (the respelled form speaks tokens
            # outside the mining alphabet, so no later tier picks it up).
            target, certificate, _ = self._certify_one(
                source, hint, library, vocabulary, max_target_pattern_length, fit,
                mine_seed + (len(source) << 40) + index,
                self._confirm_kwargs(X_confirm, X_data, min_informative,
                                     confirm_seed + (len(source) << 40) + index),
                rule_mode)
            if target is None:
                continue
            certified.append((source, tuple(target), certificate))
            if verbose:
                print(f'certified ({certificate}): {list(source)} -> {list(target)}')
        # SYMBOLIC GATE, matching the mining path (`_finalize`).
        # Every numeric acceptance above is tolerance-bounded, and the impostor family
        # lives BELOW any usable tolerance: `tanh(exp(e)) -> 1` is false by a stable
        # 1.37e-13 and came back certified 'verified' before this gate existed -- while
        # the same pair, arriving through `find_rules(proposals=...)`, was killed. The
        # parity sentence above ("exactly as sound as mined rules") is earned here, not
        # assumed: every accepted pair is re-judged by the independent symbolic
        # verifier, and kept iff its tier is one the certifying mode licenses
        # (`MODE_TIERS`, the table every file's gate reads). Fail-closed is untouched for
        # the verdicts that carry no tier at all (NO-WITNESS / UNSUPPORTED-SHAPE /
        # JUDGE-TIMEOUT / UNRESOLVED-COVERAGE): they read `reject` and drop, because an
        # unjudged certificate is an unearned one. TOLERATED passes, exactly as at the
        # mining gate.
        if not certified:
            return []
        from .verify import effective_tier, verify_ruleset
        _rep = verify_ruleset([[list(s), list(t)] for s, t, _ in certified])
        # detail entries carry lhs/rhs as SPACE-JOINED strings
        judged = {(tuple(d['lhs'].split()), tuple(d['rhs'].split())): d for d in _rep['detail']}
        mode = _file_mode(rule_mode)
        out: list[CertifiedRule] = []
        for s, t, c in certified:
            d = judged[(tuple(s), tuple(t))]
            if effective_tier(d) not in _mode_tiers(rule_mode):
                if verbose:
                    print(f'symbolic gate {d["verdict"]}: {list(s)} -> {list(t)}')
                continue
            out.append(CertifiedRule(tuple(s), tuple(t), c, mode,
                                     (d.get('basis') or {}).get(_file_mode(rule_mode),
                                                                'evidence')))
        return out

    def _certify_proposals(
            self,
            proposal_entries: list[tuple[tuple[str, ...], tuple[str, ...] | None]],
            library: Any,
            leaf_nodes: list[str],
            dummy_variables: list[str],
            X_data: np.ndarray,
            X_confirm: np.ndarray | None,
            max_target_pattern_length: int | None,
            constants_fit_challenges: int,
            constants_fit_retries: int,
            rtol: float,
            atol: float,
            min_informative: int,
            mine_seed: int,
            confirm_seed: int,
            verbose: bool,
            rule_mode: str,
            judge: Callable,
            judged: dict,
            prog: Any = None,
            node_budget: int | None = None,
            unmined: Collection[str] = ()) -> tuple[dict[str, int], list[dict[str, Any]],
                                                    dict[str, Any]]:
        """The proposal channel of :meth:`find_rules`: certify externally proposed rules
        against the just-mined rule state and merge the survivors. ``prog`` (a
        :class:`~simplipy.progress.Progress`) reports the certification as it runs,
        ``node_budget`` is the mine's scan budget (``interval_node_budget``), and ``unmined``
        the operators the mine does not mine (``_unmined``), which no proposal may hold.

        PLUMBING ONLY -- no new certification semantics. Each proposal runs the exact
        chain of :meth:`certify_rules` (vocabulary/validity check; shortest-first scan
        of THIS mine's candidate library with the engine's own result as the ordering
        mark to beat; hint verification against the same mark as the fallback;
        independent stage-2 confirmation)
        with THIS mine's evaluation matrices, challenge counts and tolerances, so a
        certified proposal is precisely as sound as a mined rule. ``X_confirm`` is None
        exactly when the mine ran with ``confirm=False``; proposals then skip stage-2
        like every mined rule of the same run.

        DETERMINISM: proposals are processed in file order against the FIXED just-mined
        state (:meth:`certify_rules` likewise never mutates the engine mid-batch), and
        per-proposal seeds are CONTENT-derived (blake2b of the source tokens on top of
        the master-derived ``mine_seed``/``confirm_seed``, the stage-2-confirm policy)
        -- never position-derived, so editing the proposals file cannot reroll the
        certification of untouched proposals.

        The certified pairs then join the ruleset through the same
        :func:`~simplipy.utils.deduplicate_rules` path as mined rules (per canonical
        source, the target lowest in the mode's serve ordering). Mutates the engine in place (rules, compiled state, core
        rules) and returns ``(counts, trail, judge_loop)``.

        THE JUDGE LOOP, AS ONE EXTRA LENGTH: the certified targets go to the
        mine's judge exactly as a length's picks do; a target the mode does not license is
        excluded and its proposal certified again without it, so the hint or a scan
        alternative of another class can still certify. A proposal left without a licensed
        target reads ``rejected`` at stage ``judge``. ``judge_loop`` records the rounds and
        the exclusions.

        ``counts`` is the per-outcome tally for the provenance sidecar: ``certified`` /
        ``already_covered`` / ``rejected`` / ``duplicate`` (certified, but canonically
        identical to an earlier certified proposal and not lower in the serve ordering) /
        ``certified_then_dropped``. The last one is filled in LATER, by
        :func:`_reconcile_proposal_census`: certification runs upstream of
        the covered-prunes and the sort promotion, so the tally this method returns
        is provisional and the reconciliation moves every certified pair the artifact
        does not contain out of ``certified``. The key is present even when zero.

        ``trail`` is the PER-PROPOSAL verdict record, one entry per input proposal in file
        order: ``{source, target, verdict, stage, certificate}``. A tally alone cannot be
        audited -- "93 rejected" does not say WHICH candidates died or at WHICH gate, so a
        reviewer cannot tell a correctly-killed hallucination from a wrongly-killed identity.
        ``stage`` names the gate that decided: ``vocabulary`` (token outside the engine's
        alphabet, or malformed), ``covered`` (SEARCH-VERIFIED: the engine already reduces
        the source and neither the library nor the hint beats the engine's own result),
        ``search`` (no target in the candidate library and no verifiable hint), ``confirm``
        (failed independent stage-2 re-verification), ``merge`` (certified but folded away as
        a duplicate), or ``accepted``. ``certificate`` is ``minimal`` (found by library scan)
        or ``verified`` (the proposal's own hint, confirmed).

        A trail entry whose pair does not survive to the artifact is rewritten by
        :func:`_reconcile_proposal_census` to the TERMINAL verdict
        ``certified_then_dropped``, keeping ``stage``/``certificate`` (it WAS certified)
        and gaining ``dropped_at`` (the stage that removed it) and ``drop_reason`` (that
        stage's own verdict for it).
        """
        assert self.engine._core is not None
        counts = {'certified': 0, 'already_covered': 0, 'rejected': 0, 'duplicate': 0,
                  'certified_then_dropped': 0}
        vocabulary = set(leaf_nodes) | (set(self.engine.operator_arity) - set(unmined))
        fit = dict(challenges=constants_fit_challenges, retries=constants_fit_retries,
                   rtol=rtol, atol=atol, min_informative=min_informative,
                   node_budget=node_budget)
        confirm = self._confirm_kwargs(X_confirm, X_data, min_informative, confirm_seed)
        certified_pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        trail: list[dict[str, Any]] = []
        # Index into `trail` for each certified pair, so the post-fold duplicate accounting
        # below can flip that proposal's verdict without re-deriving which entry it was.
        certified_trail_idx: list[int] = []

        def record(source: tuple[str, ...], target: Any, verdict: str, stage: str,
                   certificate: str | None = None) -> int:
            trail.append({'source': list(source),
                          'target': list(target) if target is not None else None,
                          'verdict': verdict, 'stage': stage, 'certificate': certificate})
            return len(trail) - 1

        pending: dict[int, dict[str, Any]] = {}

        def _first(index: int) -> dict[str, Any] | None:
            """The first certification of proposal ``index`` (None: outside the vocabulary)."""
            source, hint = proposal_entries[index]
            if not _tokens_in_vocabulary(source, vocabulary) or not self.engine.is_valid(list(source)):
                return None
            # The engine's own result is the MARK TO BEAT, never a reason to skip:
            # the serve-time ordering acceptance rides the candidate
            # scan, so 'already_covered' below is a SEARCH-VERIFIED
            # verdict ("the engine reduces it and nothing expressible beats its
            # result"), not a guess from a spelling shrink.
            # "The engine already reduces it" is asked of the mode the file serves: its
            # serve answer (the mine's mark) is an atom, or a different state from that
            # mode's own reading of the source (the serve walk only descends). A respell
            # is the same state: if the search also comes back empty-handed, the honest
            # verdict below is 'rejected', never a coverage claim nothing backs.
            mark = self.engine._core.mine_mark(list(source), rule_mode=rule_mode)
            reading = self.engine._core.mine_sources([list(source)], rule_mode=rule_mode)
            engine_reduces = len(mark) == 1 or not reading or reading[0] != list(mark)
            # Content-derived per-proposal seed offset (blake2b, not hash(): PYTHONHASHSEED
            # randomises str hashing per process).
            offset = int.from_bytes(
                hashlib.blake2b(' '.join(source).encode(), digest_size=7).digest(), 'little')
            return {'reduces': engine_reduces, 'seed': mine_seed + offset,
                    'result': self._certify_one(
                        source, hint, library, vocabulary, max_target_pattern_length,
                        fit, mine_seed + offset, confirm, rule_mode)}

        # EACH PROPOSAL IS CERTIFIED ON ITS OWN, against the fixed state with its own seed, so
        # the batch runs on the core's threads (`_in_parallel`) and its results are the serial
        # loop's, in file order.
        indices = range(len(proposal_entries))
        for index, entry in zip(indices, _in_parallel(_first, indices, prog, 'certify')):
            if entry is not None:
                pending[index] = entry

        excluded: dict[int, list] = {}
        refused_by: dict[int, list[str]] = {}
        stubborn: list[int] = []
        rounds = 0
        while True:
            rounds += 1
            picks = {i: (list(proposal_entries[i][0]), list(p['result'][0]))
                     for i, p in pending.items() if p['result'][0] is not None}
            bad = self._unlicensed(picks, rule_mode, judge, judged, dummy_variables) if picks else {}
            again: list[int] = []
            for i in sorted(bad):
                excluded.setdefault(i, []).append(list(pending[i]['result'][0]))
                refused_by.setdefault(i, []).append(bad[i])
                # the cap is per proposal, as per source in the length loop: a proposal given up
                # on gets no rule (it reads `rejected` at stage `judge`), and the lane goes on
                if len(excluded[i]) >= _JUDGE_ROUNDS_MAX:
                    stubborn.append(i)
                    pending[i]['result'] = (None, None, None)
                else:
                    again.append(i)
            if not again:
                break

            def _again(i: int) -> tuple:
                source, hint = proposal_entries[i]
                return self._certify_one(
                    source, hint, library, vocabulary, max_target_pattern_length, fit,
                    pending[i]['seed'], confirm, rule_mode, excluded=excluded[i])
            for i, result in zip(again, _in_parallel(_again, again)):
                pending[i]['result'] = result

        for index, (source, hint) in enumerate(proposal_entries):
            if index not in pending:
                counts['rejected'] += 1
                record(source, None, 'rejected', 'vocabulary')
                continue
            target, certificate, refusal = pending[index]['result']
            if target is None:
                if index in excluded:
                    counts['rejected'] += 1
                    record(source, None, 'rejected', 'judge')
                elif refusal == 'unconfirmed':
                    counts['rejected'] += 1
                    record(source, hint, 'rejected', 'confirm')
                elif pending[index]['reduces']:
                    counts['already_covered'] += 1
                    record(source, None, 'already_covered', 'covered')
                else:
                    counts['rejected'] += 1
                    record(source, None, 'rejected', 'search')
                continue
            certified_trail_idx.append(record(source, target, 'certified', 'accepted', certificate))
            certified_pairs.append((tuple(source), tuple(target)))
            if verbose:
                print(f'Proposal certified ({certificate}): {list(source)} -> {list(target)}')
        judge_loop: dict[str, Any] = {
            'judge_rounds': rounds,
            'excluded': [[list(proposal_entries[i][0]), target]
                         for i, targets in sorted(excluded.items()) for target in targets],
            # the proposals given up on, as the length loop records its sources
            'given_up': [{'source': list(proposal_entries[i][0]),
                          'refused': [self._refusal_record(
                              proposal_entries[i][0], target, why, rule_mode, judge, judged,
                              dummy_variables)
                              for target, why in zip(excluded[i], refused_by[i])]}
                         for i in sorted(stubborn)]}

        # Per-proposal accounting that mirrors the deduplicate_rules fold EXACTLY (keep
        # first canonical source unless a target strictly below it in the mode's ordering
        # arrives): a certified pair that would not change the merged set is a
        # 'duplicate', not a 'certified'.
        before = self._mode_rules(rule_mode)
        seen: dict[tuple, Any] = {}
        for key, (_, canon_target) in _dedup_keyed_rules(before, dummy_variables, self.engine,
                                                         rule_mode=rule_mode):
            if key not in seen or dedup_target_wins(self.engine, canon_target, seen[key],
                                                    rule_mode):
                seen[key] = canon_target
        for idx, (key, (_, canon_target)) in zip(
                certified_trail_idx,
                _dedup_keyed_rules(certified_pairs, dummy_variables, self.engine,
                                   rule_mode=rule_mode)):
            if key in seen and not dedup_target_wins(self.engine, canon_target, seen[key],
                                                     rule_mode):
                counts['duplicate'] += 1
                trail[idx].update(verdict='duplicate', stage='merge')
            else:
                counts['certified'] += 1
                seen[key] = canon_target
        if certified_pairs:
            # The SAME merge path as mined rules: per canonical source, the lowest target.
            self._install(rule_mode, deduplicate_rules(
                before + certified_pairs, dummy_variables, verbose=verbose,
                engine=self.engine, rule_mode=_file_mode(rule_mode)))
        if verbose:
            print(f"Proposals: {len(proposal_entries)} processed -> "
                  f"{counts['certified']} certified, {counts['already_covered']} already covered, "
                  f"{counts['rejected']} rejected ({len(judge_loop['given_up'])} given up), "
                  f"{counts['duplicate']} duplicate")
        return counts, trail, judge_loop

    def find_rules(
            self,
            max_source_pattern_length: int = 7,
            max_target_pattern_length: int | None = None,
            dummy_variables: int | list[str] | None = None,
            extra_internal_terms: list[str] | None = None,
            X: np.ndarray | int | None = None,
            constants_fit_challenges: int = 16,
            constants_fit_retries: int = 16,
            output_file: str | None = None,
            reset_rules: bool = True,
            prune: bool | str = False,
            verbose: bool = False,
            rtol: float = 1e-9,
            atol: float = 1e-12,
            min_informative: int | None = None,
            seed: int | None = 42,
            confirm: bool = True,
            relaxed_kruskal: bool = True,
            proposals: str | list | dict | None = None,
            promote_sorts: bool = True,
            symbolic_gate: bool = True,
            snapshot_at: dict[int, str] | None = None,
            judge: Callable | None = None,
            judge_processes: int = 4,
            interval_node_budget: int | None = None,
            judge_warn_s: float = JUDGE_WARN_S,
            judge_fail_s: float = JUDGE_FAIL_S,
            offer_final_rules: bool = True,
            modes: Any = None,
            operator_max_length: dict[str, int] | None = None,
            stop_after_length: int | None = None,
            shard: tuple[int, int] | None = None,
            merge: list[str] | None = None,
            checkpoint_file: str | None = None,
            split_loop: bool = False) -> None:
        """Systematically discovers new simplification rules.

        This method automates the discovery of simplification rules, one file per mode
        (``rules_strict.json``, ``rules_permissive.json``), each mined in its own mode. It
        operates in two phases:
        1.  **Generation**: It combinatorially generates all possible valid
            expressions up to `max_source_pattern_length`.
        2.  **Verification**: It tests each generated expression for equivalence
            with any shorter expression, natively on the compiled Rust core
            (rayon-parallel across all cores; see Notes). Equivalences are found
            by evaluating both expressions on random numerical data.

        Discovered rules are deduplicated, compiled into the running engine, and
        can optionally be saved to disk.

        Parameters
        ----------
        max_source_pattern_length : int, optional
            The maximum length of expressions to generate and test.
        max_target_pattern_length : int or None, optional
            The maximum length of a valid simplified expression. If None, any
            shorter expression is considered a valid simplification.
        dummy_variables : int or list[str] or None, optional
            The variables to use when generating expressions.
        extra_internal_terms : list[str] or None, optional
            Additional leaf nodes (e.g., '<constant>') to include.
        X : np.ndarray or int or None, optional
            The numerical data for testing equivalence. If an int, specifies
            the number of samples to generate. If None, defaults to 1024 samples.
        constants_fit_challenges : int, optional
            Number of random constant sets to test for equivalence.
        constants_fit_retries : int, optional
            Number of retries for the curve fitting process.
        output_file : str or None, optional
            If provided, saves the discovered rules to this JSON file. A mine writes
            ``<output_file>.checkpoint.json`` after every completed length and the rule
            files once, when each mode's mine ends.
        reset_rules : bool, optional
            If True, clears existing rules before starting.
        prune : bool or str, optional
            If ``'covered'``, runs :meth:`prune_covered_rules` after the
            length loop, removing any rule the remaining rules cover
            behaviorally (compositional, can be expensive for large rule
            sets). ``True`` (a retired prune) raises immediately. Defaults to
            False.
        verbose : bool, optional
            If True, shows progress bars and status updates.
        rtol : float, optional
            Relative tolerance of the numerical equivalence check. The default (1e-9)
            is deliberately strict: looser tolerances (e.g. 1e-5) accept saturation
            plateaus (tanh/exp towers within tolerance of 1 or 0 over the whole
            sample) as identities.
        atol : float, optional
            Absolute tolerance of the numerical equivalence check (default 1e-12).
        min_informative : int or None, optional
            Minimum number of SOURCE-FINITE evidence rows (accumulated across challenge
            instances) required to certify a rule. Defaults to ``X.shape[0] // 8``. This
            is the vacuous-acceptance gate: an almost-everywhere-NaN source (e.g.
            ``asin(cosh(_0))``) has no evidence and cannot be rewritten by its corner
            values alone.

            Equivalence is GENERIC (with domain extension): rows where the source is
            finite bind (the replacement must be finite and equal within tolerance);
            rows where the source is NaN/inf are extendable (``div(_0, _0) -> 1``
            certifies -- the 0/0 limit -- and ``log(exp(_0)) -> _0`` certifies under
            float64 overflow). The reverse stays rejected: a replacement that is NaN where
            the source is finite loses a defined value.
        seed : int or None, optional
            Seed for the evaluation matrix, constant challenges and per-source RNG
            streams. The default (42) makes the mine REPRODUCIBLE run-to-run; pass
            None for entropy-based seeding.
        confirm : bool, optional
            If True (default), every mined rule is re-verified on an independent,
            twice-as-wide X with fresh constant draws before it enters the rule set
            (stage-2 confirmation; kills data-luck accepts).
        relaxed_kruskal : bool, optional
            If True (the default), EVERY source is searched with the engine's own
            result as the mark to beat: only targets strictly below that mark in
            the serve-time reduction ordering are selectable (the acceptance rides
            the candidate scan itself). False restores strict Kruskal pruning:
            a source the engine already reduces is skipped entirely -- including
            sources canonicalization merely RESPELLS shorter, whose respelled form
            may never re-enter the ladder (a documented recall loss). The relaxed
            mine finds one-step shortcut rules the strict mine provably cannot
            (degenerate constant collapses like ``C * acos(np.e) -> <constant>``
            and diagonal-collection shortcuts like ``exp(t)*exp(t) -> exp(t+t)``).
        proposals : str or list or dict or None, optional
            The PROPOSAL CHANNEL (LLM- or human-proposed identities): a path to a
            proposals JSON file, or the equivalent in-memory object. Two schemas are
            accepted -- the consolidated artifact format (a dict with key
            ``"proposals"``) and a bare list, both holding ``{source, target?}``
            objects with prefix token lists (``target`` is used as the certification
            HINT; extra keys are ignored). After the mining length loop completes and
            BEFORE the optional prune, every proposal runs the exact certification
            chain of :meth:`certify_rules` against the just-mined rule state, with
            this mine's evaluation matrices, challenges, tolerances and
            master-seed-derived seeds: every proposal is SEARCHED with the engine's
            own result as the ordering mark to beat (``already_covered`` is a
            search-verified verdict, never a spelling-shrink guess), and a certified
            proposal joins the ruleset through the same
            :func:`~simplipy.utils.deduplicate_rules` path. Deterministic: file
            order, content-derived per-proposal seeds (the stage-2-confirm policy).
            The provenance sidecar records the proposals file, its sha256, and the
            per-outcome counts (``certified`` / ``already_covered`` / ``rejected``
            / ``duplicate``). Config key ``proposals:`` in the find-rules YAML.
        promote_sorts : bool, optional
            Run the sort-promotion ladder after the prune, re-certifying every rule at the
            stronger ``_``/``!``/``$`` sorts and shipping it at the strongest one it
            certifies. On by default, so a default mine emits the ruleset that is
            deployed. Pass ``False`` for a raw,
            entirely ``?``-sorted mine (promotion is fail-safe, so ``False`` costs only
            composite-subtree recall, never soundness).
        snapshot_at : dict[int, str] or None, optional
            LADDER RE-USE: ``{source_length: output_path}``. The cells of one ``j`` form a
            PREFIX CHAIN -- mining ``(7, 4)`` does all the work of ``(5, 4)`` and ``(6, 4)``
            on its way up, because lengths are mined shortest-first, the per-source seed is
            ``mine_seed + (length << 40)`` (indexed by length alone, not by how far the climb
            goes), the master seeds are drawn BEFORE the universe is built, and enumeration
            consumes no randomness. So a climb can emit each shorter cell as it passes
            through it: at the end of a listed length the full post-pass (proposals, prune,
            promotion) runs on a COPY of the mine and writes that cell's artifact plus a
            sidecar recording its ladder origin, then the raw un-pruned state is restored and
            the climb continues. This makes one ``(7, 4)`` run produce ``(5, 4)``, ``(6, 4)``
            and ``(7, 4)`` for the price of the tallest. A snapshot at or above
            ``max_source_pattern_length`` is refused: that cell is the run's own output.
        judge : callable or None, optional
            The judge of the per-length loop: ``judge(pairs) -> tiers``, the effective
            judged tier of each served ``(lhs, rhs)`` pattern. A pick whose tier the file's
            mode does not license is excluded and its source re-scanned. ``None`` uses
            :func:`judge_tiers` (the contract judge) with ``judge_processes`` workers.
        judge_processes : int, optional
            Worker processes of the default judge (CLI `--judge-processes`). Neither the
            verdicts nor the files and sidecars depend on it: what a worker's judgments move in
            the miss counters is counted as the parent's.
        interval_node_budget : int or None, optional
            The interval layer's subdivision node budget for this mine (``None``: the
            default, 400,000). An exhausted search is undecided and refuses its candidate;
            raise it when the sidecar's ``interval_undecided`` counters flag systematic
            exhaustion. It bounds the mine's own scan (its acceptance's searches) and is
            recorded in the sidecar's parameters; the judge and the engine's answers read
            the default, so a verdict is the one `verify-mine` and `verify_rule` reach.
        judge_warn_s, judge_fail_s : float, optional
            The judge's watchdog. A mine judges with no wall-clock timeout, so no verdict
            depends on the machine's load; a judgment still running after ``judge_warn_s``
            seconds (default 60) is logged, and one past ``judge_fail_s`` (default 600) fails
            the mine with the rule's name. Recorded in the sidecar's parameters.
        offer_final_rules : bool, optional
            Offer the permissive mine the finished strict file (default True). Permissive includes
            strict: every rule of the strict file holds in permissive. The permissive file is mined
            last, and every rule of the strict file runs through its proposal lane: certified by
            permissive's own acceptance and judge, it enters where permissive's answer is not
            already as low, under permissive's own ordering and liveness, and the coverage gate
            (``covers_strict``) checks that the file covers the strict file. The permissive sidecar
            pins the file (``offered``: name, sha256, count) beside the lane's outcomes. Config
            key ``offer_final_rules``; recorded in the sidecar's parameters.
        modes : list[str] or None, optional
            The modes to mine (``'strict'``, ``'permissive'``; ``None``, the default, mines
            both). The other mode's file is left as it is. ``permissive`` mines with the
            ``strict`` file at the output path in the default slot, and is offered it
            (``offer_final_rules``), which must then exist. Each mined file's sidecar and
            final-gate line are its own, as in a full mine.
        operator_max_length : dict[str, int] or None, optional
            The per-length operator set: ``{operator: n}`` keeps ``operator`` out of every
            source and every candidate longer than ``n`` tokens, so it is mined through length
            ``n`` and not beyond (``{'besseli': 4}`` mines ``besseli`` in sources and targets of
            at most 4 tokens). An operator the mapping does not name appears at every length;
            ``None`` (the default) and ``{}`` name none. The mine's cell is the universe this
            gives: the overlap completion offers, and the overlap gate demands, only
            completions whose source lies in it. Proposals and the offered strict file are not
            bounded by it, as they are not by ``max_source_pattern_length``. Recorded in the
            sidecar's parameters, so a checkpoint of another setting is not resumed. Config key
            ``operator_max_length``.
        stop_after_length : int or None, optional
            End the run once a mode completes this length, leaving its checkpoint (the mode's
            file is not written and the later modes are not started); the same mine run again
            resumes there. Must lie below ``max_source_pattern_length``. The modes before it,
            if finished, are reused.
        shard : tuple[int, int] or None, optional
            ``(i, n)``: SCAN SHARD ``i`` of ``n`` of the length after the checkpoint of the
            first mode not yet finished, and end the run. The shard scans the sources of that
            length at every ``n``-th global index from ``i``, as the single-machine mine's
            first scan does (without exclusions, under the rules of the shorter lengths),
            judges what the first judge round asks of its picks, and writes
            ``<mode file>.shard-<length>-<i>-of-<n>.json``. Shards are independent runs, on
            any machine with the same environment; one that dies is run again alone.
        merge : list[str] or None, optional
            The MERGE of a split length: the files of every shard of the split (``[]``: those
            beside the mode's file). A file of another mine, mode, length or split, a missing
            shard and a shard given twice refuse the merge. The shards' picks are the length's
            first scan; the judge loop runs from them, re-scanning what it refuses, and the
            mine goes on as the single-machine mine does after its scan, to its files. The
            files and their sidecars equal a single-machine mine's, save the timings and the
            ``resumed`` record of the runs.
        checkpoint_file : str or None, optional
            The checkpoint a shard reads (default ``<mode file>.checkpoint.json``).
        split_loop : bool, optional
            SPLIT THE JUDGE LOOP of the length after the checkpoint as its first scan is split:
            the run that judges a round of it (the merge of the scan's shards, a run of the
            length, or the merge of a round's shards) ends after a round that leaves sources
            to re-scan, its checkpoint holding the loop. A ``shard`` run then re-scans every
            ``n``-th of the round's sources from ``i``, each with the targets excluded for it,
            judges what the next round asks of its picks, and writes
            ``<mode file>.shard-<length>-round-<r>-<i>-of-<n>.json``; a ``merge`` reads them,
            refusing a shard of another round as one of another mine, and judges the next
            round. A run without either re-scans the round's sources itself, so a split loop
            can be finished on one machine after any round. The files and sidecars equal a
            single-machine mine's, save the timings and the ``resumed`` record. ``False`` (the
            default): the loop runs where its first round is judged.

        Notes
        -----
        The mine runs NATIVELY on the compiled Rust core (``simplipy._core``),
        parallelized over all cores via rayon; cap it with the ``RAYON_NUM_THREADS``
        environment variable.
        """
        if not isinstance(prune, bool) and prune != 'covered':
            raise ValueError(f"prune must be a bool or 'covered', got {prune!r}")
        mined_modes = _mine_modes(modes)
        operator_max_length = _operator_max_length(operator_max_length, self.engine.operator_arity)
        _split_run_checks(shard, merge, stop_after_length, checkpoint_file, output_file,
                          max_source_pattern_length, split_loop)
        if isinstance(judge_processes, bool) or not isinstance(judge_processes, int) \
                or judge_processes < 1:
            raise ValueError(f'judge_processes must be a positive integer, got {judge_processes!r}')
        if prune is True:
            # Fail HERE, not after the length loop, which can end a week-scale mine.
            raise ValueError(
                "prune=True (the redundant-rule prune) died with the legacy kernel; "
                "use prune='covered' (AC-judged behavioral coverage) or prune=False")

        # Proposal channel: load + normalize FIRST (a malformed proposals file must fail
        # here, before any mining compute is spent). None stays None: only an explicitly
        # given batch (even an empty one) activates the pass in _find_rules_native.
        proposal_entries: list[tuple[tuple[str, ...], tuple[str, ...] | None]] | None = None
        proposal_record: dict | None = None
        if proposals is not None:
            proposal_entries, proposal_record = _load_proposals(proposals)
            if verbose:
                print(f'Loaded {len(proposal_entries):,} proposals'
                      + (f' from {proposal_record["file"]}' if proposal_record['file'] else ''))

        # Signal handler for main process
        interrupted = False

        def signal_handler(signum: Any, frame: Any) -> None:
            nonlocal interrupted
            interrupted = True
            print("\nInterrupt received, cleaning up...")

        # All the initialization from the sequential version
        extra_internal_terms = extra_internal_terms or []

        def _default_dummy_variables() -> list[str]:
            max_leaf_nodes_if_operators_binary = int(max_source_pattern_length - (max_source_pattern_length - 1) / 2)
            dummies = [f"x{i}" for i in range(max_leaf_nodes_if_operators_binary)]
            if verbose:
                print(f"Using {len(dummies)} dummy variables: {dummies}")
            return dummies

        dummy_variables = self._resolve_dummy_variables(dummy_variables, default=_default_dummy_variables)

        # Ladder snapshots: fail closed on a length this climb never completes, rather than
        # silently writing nothing (a missing artifact would be discovered days later).
        snapshot_at = {int(k): str(v) for k, v in (snapshot_at or {}).items()}
        for _length in sorted(snapshot_at):
            if not 1 <= _length < max_source_pattern_length:
                raise ValueError(
                    f'snapshot_at length {_length} must satisfy 1 <= length < '
                    f'max_source_pattern_length ({max_source_pattern_length}); the top cell is '
                    f'written to output_file.')

        # (The reset runs under the single-flight lock
        # below, so a REJECTED call cannot destroy the caller's rules; nothing between here
        # and the acquire reads the
        # ruleset, so the mine's semantics are unchanged.)

        # The mine's X is SEEDED (reproducibility) and defaults to a heavy-tailed MIXTURE
        # (N(0,5) + wide uniform + signed log-uniform magnitudes + special values, see
        # _mining_sample_x), so equivalence certification sees the value ranges that
        # rule APPLICATION will see (wildcards bind arbitrary subtree values).
        _rng = np.random.default_rng(seed)
        if X is None:
            X_data = self._mining_sample_x(1024, len(dummy_variables), _rng)
        elif isinstance(X, int):
            X_data = self._mining_sample_x(X, len(dummy_variables), _rng)
        else:
            X_data = np.asarray(X, dtype=np.float64)
        if min_informative is None:
            # Floor at 1 (mirrors the rust FFI default `(n_rows/8).max(1)`): a small X
            # (< 8 rows) must never yield 0, which would disable the evidence gate and
            # re-admit the vacuous all-NaN/inf accepts it exists to kill.
            min_informative = max(X_data.shape[0] // 8, 1)

        # Independent, wider confirm matrix + derived integer seeds (drawn from the same
        # master stream, so one `seed` reproduces the whole mine).
        X_confirm = self._mining_sample_x(2 * X_data.shape[0], len(dummy_variables), _rng) if confirm else None
        mine_seed = int(_rng.integers(2 ** 62))
        confirm_seed = int(_rng.integers(2 ** 62))

        leaf_nodes = dummy_variables + extra_internal_terms
        non_leaf_nodes = dict(sorted(self.engine.operator_arity.items(), key=lambda x: x[1]))

        # --- Phase 1: build the source/candidate universe (see _build_source_universe) ---
        expressions_of_length, counts = self._build_source_universe(
            leaf_nodes, non_leaf_nodes, max_source_pattern_length, verbose, operator_max_length)

        total_expressions = sum(len(v) for v in expressions_of_length.values())

        if verbose:
            print(f"Finished generating expressions up to size {max_source_pattern_length}. Total expressions: {total_expressions:,}")
            for length, expressions in sorted(expressions_of_length.items()):
                print(f"Size {length}: {len(expressions):,} expressions")

        # PROVENANCE (see _build_mine_provenance).
        provenance = self._build_mine_provenance(
            X=X, X_data=X_data, counts=counts,
            expressions_of_length=expressions_of_length,
            max_source_pattern_length=max_source_pattern_length,
            max_target_pattern_length=max_target_pattern_length,
            dummy_variables=dummy_variables,
            extra_internal_terms=extra_internal_terms,
            constants_fit_challenges=constants_fit_challenges,
            constants_fit_retries=constants_fit_retries,
            rtol=rtol, atol=atol, min_informative=min_informative,
            seed=seed, mine_seed=mine_seed, confirm_seed=confirm_seed,
            confirm=confirm,
            relaxed_kruskal=relaxed_kruskal, prune=prune, reset_rules=reset_rules,
            interval_node_budget=interval_node_budget,
            judge_warn_s=judge_warn_s, judge_fail_s=judge_fail_s,
            offer_final_rules=offer_final_rules,
            operator_max_length=operator_max_length,
            promote_sorts=promote_sorts, symbolic_gate=symbolic_gate)
        if proposal_record is not None:
            # The sidecar pins the proposal batch (file + sha256 + count); the per-outcome
            # counts are filled in by the proposal pass itself (_find_rules_native).
            provenance['proposals'] = proposal_record

        # --- Phase 2: mine natively on the Rust engine (the only mining path since 0.5.0) ---
        # SINGLE-FLIGHT: fail fast if another mine is active in this process (see
        # _MINE_LOCK). Acquired HERE, directly above the try whose finally releases it
        # -- the validation/prep above may raise (that is its job), and acquiring any
        # earlier would leak the lock on those paths.
        if not _MINE_LOCK.acquire(blocking=False):
            raise RuntimeError(
                "another find_rules mine is active in this process; mines are "
                "single-flight (the interval soundness counters recorded in the "
                "provenance sidecar are process-global)")
        # The reset happens UNDER the single-flight lock: a rejected
        # call must leave the engine exactly as it found it.
        if reset_rules:
            self.engine._replace_rules([])
        # Graceful-interrupt handler: MAIN THREAD ONLY -- `signal.signal` raises
        # ValueError anywhere else (installing it there would make find_rules
        # unusable from worker threads, and installing it before the prep code could
        # leak it past an early raise). Off the main thread the mine runs
        # without interrupt cleanup; `interrupted` then simply never fires.
        handler_installed = False
        old_handler = None
        if threading.current_thread() is threading.main_thread():
            old_handler = signal.signal(signal.SIGINT, signal_handler)
            handler_installed = True
        try:
            if reset_rules:
                # every mode's set starts empty: each file is mined from nothing
                self.engine.permissive_simplification_rules = None
            else:
                for rule_mode, _ in _MINE_MODES[1:]:  # a set deferred by `modes=` loads now
                    self.engine._ensure_mode_loaded(rule_mode)
            # EACH MODE'S MINE STARTS FROM ITS OWN SET, never from another mode's: a mine reads
            # its set in its own canon, and another mode's facts read there are not facts. A
            # mode with no set of its own starts from nothing.
            initial = {rule_mode: self._mode_rules(rule_mode) for rule_mode, _ in _MINE_MODES}
            finals: dict[str, list] = {}
            # Every finished cell of every mode, by (rule mode, the cell's strict path): the
            # permissive mine, which runs last, is offered the strict cell it shares a path with
            # (`offer_final_rules`), a ladder snapshot as well as the run's own.
            cells: dict[tuple[str, str | None], list] = {}
            # A mode left out of `modes` keeps its file, and the modes mined beside it read it.
            for rule_mode, file_mode in _MINE_MODES:
                if rule_mode in mined_modes:
                    continue
                for cell_path in [output_file, *snapshot_at.values()]:
                    path = None if cell_path is None else _mode_paths(cell_path)[file_mode]
                    if path is not None and os.path.exists(path):
                        with open(path) as file:
                            kept_rules = [(tuple(lhs), tuple(rhs)) for lhs, rhs in json.load(file)]
                        cells[(rule_mode, cell_path)] = kept_rules
                        if cell_path == output_file:
                            finals[rule_mode] = kept_rules
            for rule_mode, _file_mode in _MINE_MODES:
                if interrupted:
                    break
                if rule_mode not in mined_modes:
                    continue
                # Permissive mines against the finished strict set in the default slot, as its
                # file is served beside it.
                self.engine._replace_rules(finals.get('default', initial['default']))
                ended = self._find_rules_native(
                    dict(expressions_of_length),
                    max_source_pattern_length,
                    max_target_pattern_length,
                    dummy_variables,
                    X_data,
                    constants_fit_challenges,
                    constants_fit_retries,
                    output_file,
                    prune,
                    verbose,
                    lambda: interrupted,
                    rtol=rtol,
                    atol=atol,
                    min_informative=min_informative,
                    mine_seed=mine_seed,
                    confirm_seed=confirm_seed,
                    X_confirm=X_confirm,
                    relaxed_kruskal=relaxed_kruskal,
                    provenance=copy.deepcopy(provenance),
                    proposal_entries=proposal_entries,
                    leaf_nodes=leaf_nodes,
                    promote_sorts=promote_sorts,
                    symbolic_gate=symbolic_gate,
                    snapshot_at=snapshot_at,
                    rule_mode=rule_mode,
                    initial_rules=initial[rule_mode],
                    finals=finals,
                    judge=judge if judge is not None else functools.partial(
                        judge_tiers, processes=judge_processes, warn_s=judge_warn_s,
                        fail_s=judge_fail_s),
                    judge_warn_s=judge_warn_s,
                    judge_fail_s=judge_fail_s,
                    cells=cells,
                    offer_final_rules=offer_final_rules,
                    judge_processes=judge_processes,
                    operator_max_length=operator_max_length,
                    shard=shard, merge=merge, stop_after_length=stop_after_length,
                    split_loop=split_loop,
                    checkpoint_file=checkpoint_file,
                    node_budget=interval_node_budget,
                )
                if ended == 'stopped':
                    break  # a shard written, or a checkpoint to split the next length from
                if ended == 'final':
                    # the first mode not yet finished took the merge and the split loop
                    merge, split_loop = None, False
            # The engine ends holding the files it wrote, as it would load them.
            if 'default' in finals:
                self.engine.permissive_simplification_rules = finals.get('permissive')
                self.engine._rule_canons.clear()  # each set was mined in its own mode
                self.engine._replace_rules(finals['default'])
        finally:
            if handler_installed:
                signal.signal(signal.SIGINT, old_handler)
            _MINE_LOCK.release()


def verify_mine(rules_path: str, mode: Any, operators: dict, *,
                judge: Callable | None = None, judge_processes: int = 4,
                judge_fail_s: float = JUDGE_FAIL_S) -> dict:
    """The re-mine gates of one mined file, in its own mode.

    ``rules_path`` is a rule file a mine wrote, read beside its provenance sidecar;
    ``mode`` the mode it serves (``'strict'``, ``'permissive'`` or a
    :class:`~simplipy.Mode` member); ``operators`` the engine's operator table. Each gate holds
    or names what breaks it:

    - ``sidecar``: the sidecar exists, records a final, uninterrupted mine, and its mode is
      ``mode``;
    - ``file``: the file is the one the sidecar describes -- its bytes' sha256 is the one the
      mine recorded (``resume.rules_sha256``), and so are its rule count and its count per
      left-side length (``progress``), so a reordered, edited or truncated file fails;
    - ``rules``: the file holds rules (an empty file passes every other gate vacuously);
    - ``twin_shadow``: no row the mode's load would mint anyway (a twin-shadow owner);
    - ``engine_owned_law``: no rule that is a respelling within one canonical state, or an
      instance of the distributive law as the search applies it (``law_instance``); a sign
      pull through an odd function (``neg sin _0 -> sin neg _0``) is a respelling within one
      canonical state;
    - ``unlicensed``: every file spelling is licensed in the mode (``verify.licensed``: the
      judge's tier and the named policies) and every entry the mode serves from it carries a
      judged tier the mode holds (the mine's final gate, with ``judge``);
    - ``preempted``: no ground rule whose left side the rule-less engine of the mode already
      takes to its right side's state: a ground fact the engine folds (``log (-3) ->
      float("nan")``) is not a rule;
    - ``dead``: every rule is live -- the engine holding the file takes each instance of a
      rule's left side to its right side or below (``_dead_rules``); a rule another rule
      shadows on its own instance ships and never decides an answer;
    - ``overlaps``: where two rules overlap and the paths do not join, the completion the
      mode licenses is in the file (``_overlap_gate``), within the mine's cell (a completion
      source no longer than the sidecar's ``max_source_pattern_length``, holding no operator
      its ``operator_max_length`` keeps out of that length and no literal but the universe's
      leaves, its ``dummy_variables`` and ``extra_internal_terms``); the completions it
      does not license are listed under ``overlaps_refused`` with the judge's tier, the policies
      that refuse it and the judge's verdict, and so are those the mine's acceptance refuses, by
      the check's name (``dead``: it would never fire on its own instance;
      ``overlaps_refused_by`` counts them by name); those whose source the mint refuses as
      undecided are listed under ``overlaps_undecided``, in strict those its row agreement
      refuses on the mine's rows under ``overlaps_prefilter``, those beyond the cell are
      counted under
      ``overlaps_beyond_cell``, and none of these fails;
    - ``translation``: the mode's load subsumes and drops nothing;
    - ``fingerprint``: the sidecar's measure record is of ``mode``, holds every probe, and
      prices each as this engine does;
    - ``env_switches``: the mine ran with no ``SIMPLIPY_*`` switch set, and so does this
      check;
    - ``operators``: ``operators`` is the mine's table: its names are the ones the sidecar records
      and, where the sidecar records the table's digest (``operators_digest``, family and slow
      included), the digest is this table's;
    - ``offered`` (``permissive`` only): the mine was offered the strict file, and the file its
      sidecar pins lies beside this one with the pinned sha256;
    - ``covers_strict`` (``permissive`` only): permissive includes strict, so the file covers the
      pinned strict file -- on each strict rule's generic instance, permissive's answer costs no more,
      in permissive's price, than the rule's right side (``_uncovered_strict_rules``);
    - ``ground_exact``: every ground rule holds in the file's mode by the core's ground evaluator,
      the one the engine's fold and the judge read (``_ground_rules_refused``): in ``strict`` where
      float64 gives both sides one double, or the reals give both one value and float64's kinds
      agree (``exp(sin(np.pi)) -> 1`` holds, ``sin(np.pi) -> 0.1`` does not); in ``permissive``
      where the table's two values agree at float resolution (``0*tan(asin(1)) -> 0`` does not:
      the left side has no value);
    - ``unmined``: no rule mentions an operator the mine supports and does not mine, one its
      sidecar's ``operator_max_length`` bounds at 0 (``_unmined``);
    - ``basis``: the sidecar records what every rule's verdict rests on in the mode, proved or
      evidence (``judge_bases``), one entry per rule of the file, and each entry is the one the
      judge gives the rule again here (a record relabelled from ``evidence`` to ``proved``
      fails, naming the rule, the recorded basis and the judged one).

    Returns ``{'file', 'mode', 'ok', 'libm', 'gates': {name: {'ok', 'count', 'examples'}},
    'basis'}``, ``basis`` the number of rules the sidecar records as proved and as held on
    evidence alone. ``libm`` sets this host's libm beside the one the mine read: the fingerprint
    the sidecar records (``environment.libm_fingerprint``, ``recorded``, with ``recorded_on``, its
    host and libc), this host's (``host``, with ``host_libc``), and whether they are one
    (``match``; ``None`` where the sidecar records none, or one over the probe battery of a
    simplipy before 0.15). It is no gate: the judge reads float64 through this host's libm, so
    where the two differ a gate can fail here for a rule that holds on the mining host, and
    ``simplipy verify-mine`` prints it before the gate lines.

    The judge reads its own battery, the one every caller's judgment reads. Each judgment runs
    under the mine's watchdog (:func:`_watched_judgments`): one still running after
    ``judge_fail_s`` seconds (default 600, the mine's) stops the check with a ``RuntimeError``
    rather than file a verdict the clock decided. The limit reaches every judge the gates call
    (the default judge of ``unlicensed`` and ``overlaps``, the overlap gate's verdicts and the
    ``basis`` gate's judgment; a custom ``judge`` keeps its own), and a longer one changes no
    verdict: it only waits longer for it.
    """
    return _verify_mine(rules_path, mode, operators, judge=judge, judge_processes=judge_processes,
                        judge_fail_s=judge_fail_s)


def _verify_mine(rules_path: str, mode: Any, operators: dict, *,
                 judge: Callable | None, judge_processes: int, judge_fail_s: float) -> dict:
    from .engine import SimpliPyEngine, _RULE_MODE, _coerce_mode
    mode = _coerce_mode(mode).name
    rule_mode = _RULE_MODE[_coerce_mode(mode)]
    with open(rules_path, 'rb') as file:
        raw = file.read()
    rules = [(tuple(lhs), tuple(rhs)) for lhs, rhs in json.loads(raw)]
    sidecar_path = rules_path + '.provenance.json'
    sidecar: dict = {}
    if os.path.exists(sidecar_path):
        with open(sidecar_path) as file:
            sidecar = json.load(file)
    engine = SimpliPyEngine(operators=operators, rules=[])
    miner = RuleMiner(engine)
    miner._install(rule_mode, rules)
    gates: dict[str, list] = {}
    # NOTHING PASSES VACUOUSLY: the file is a finished mine of this mode, and holds rules.
    progress = sidecar.get('progress') or {}
    gates['sidecar'] = (
        [['no provenance sidecar', sidecar_path]] if not sidecar else
        ([['not final', progress.get('final')]] if progress.get('final') is not True else [])
        + ([['interrupted', True]] if progress.get('interrupted') else [])
        + ([['mode', sidecar.get('mode'), mode]] if sidecar.get('mode') != mode
           else []))
    gates['rules'] = [] if rules else [['the file holds no rules', rules_path]]
    # The file is the one its sidecar describes: its bytes' sha256 is the one the mine recorded
    # (`resume.rules_sha256`), and so are its rule count and its count per left-side length
    # (`progress`). A reordered, edited, demoted or truncated file fails here by name.
    recorded_sha = (sidecar.get('resume') or {}).get('rules_sha256')
    by_length: dict[str, int] = {}
    for lhs, _ in rules:
        by_length[str(len(lhs))] = by_length.get(str(len(lhs)), 0) + 1
    gates['file'] = (
        [['no provenance sidecar', sidecar_path]] if not sidecar else
        ([['the sidecar records no sha256 of its file', None, None]] if recorded_sha is None else
         [['sha256', recorded_sha, hashlib.sha256(raw).hexdigest()]]
         if recorded_sha != hashlib.sha256(raw).hexdigest() else [])
        + ([['rules_total', progress.get('rules_total'), len(rules)]]
           if progress.get('rules_total') != len(rules) else [])
        + ([['rules_by_lhs_length', progress.get('rules_by_lhs_length'), by_length]]
           if progress.get('rules_by_lhs_length') != by_length else []))
    load_gates = _rule_gates(engine, rule_mode, rules)
    gates['twin_shadow'] = load_gates['twin_shadow']
    gates['engine_owned_law'] = load_gates['engine_owned_law']
    # every judge the gates call runs under the one watchdog limit (a custom judge keeps its own);
    # the watchdog warns before it fails, so a limit below its warning brings the warning down
    warn_s = min(JUDGE_WARN_S, judge_fail_s)
    tiers = judge if judge is not None else functools.partial(
        judge_tiers, processes=judge_processes, warn_s=warn_s, fail_s=judge_fail_s)
    gates['unlicensed'] = miner._final_gate(rule_mode, tiers, {})[1]
    gates['preempted'] = [[list(lhs), list(rhs)] for lhs, rhs in rules
                          if _preempted_by(engine, lhs, rhs, mode)]
    gates['dead'] = _dead_rules(engine, rule_mode, rules)
    params = sidecar.get('params') or {}
    # the cell's literals are the universe's leaves the sidecar records (a sidecar recording
    # none bounds no literal)
    leaves = None if 'extra_internal_terms' not in params else \
        list(params.get('dummy_variables') or []) + list(params['extra_internal_terms'] or [])
    names = params.get('dummy_variables')
    gates['overlaps'], overlaps_refused, beyond, overlaps_prefilter, overlaps_undecided = _overlap_gate(
        engine, rule_mode, rules, tiers,
        functools.partial(judge_verdicts, processes=judge_processes, warn_s=warn_s,
                          fail_s=judge_fail_s),
        max_source=params.get('max_source_pattern_length'),
        operator_max_length=params.get('operator_max_length'),
        prefilter=_sidecar_prefilter(engine, sidecar) if rule_mode == 'default' else None,
        literals=None if leaves is None else _cell_literals(engine, leaves, rule_mode),
        # the mint's undecided reading over the mine's variables and scan budget; a sidecar
        # recording no variables excuses nothing
        undecided=(_undecided_reading(engine, names, params.get('interval_node_budget'))
                   if names else None))
    gates['translation'] = load_gates['translation']
    recorded = sidecar.get('measure')
    if isinstance(recorded, dict):
        # Every probe is recorded, in this file's mode, at this engine's price: a probe the
        # record lacks is one it cannot vouch for (an empty record vouches for nothing).
        moved, unrecorded = engine._measure_drift(recorded)
        gates['fingerprint'] = (
            [[probe, old, now] for probe, (old, now) in sorted(moved.items())]
            + [[probe, None, 'unrecorded'] for probe in unrecorded]
            + ([['the measure record is of mode', recorded.get('mode'), mode]]
               if recorded.get('mode') != mode else []))
    else:
        gates['fingerprint'] = [['no measure record in the sidecar', None, None]]
    recorded_env = (sidecar.get('soundness') or {}).get('env_overrides')
    gates['env_switches'] = (
        [['the sidecar records no env_overrides', None]] if recorded_env is None else
        [[key, value] for key, value in sorted(recorded_env.items())]
        + [[key, value] for key, value in env_overrides().items()])
    # The operator table is the mine's: the names its sidecar records (`operators`) and, where it
    # records one, the whole table's digest (`operators_digest`, family and slow included), so a
    # check under a table that drops `slow:` or changes a spec fails here instead of reading every
    # other gate under another table.
    recorded_ops, recorded_digest = sidecar.get('operators'), sidecar.get('operators_digest')
    digest = _operators_digest(engine._operators_config)
    gates['operators'] = (
        [['the sidecar records no operators', None, None]] if not isinstance(recorded_ops, list) else
        ([['operators', sorted(recorded_ops), sorted(engine.operator_arity)]]
         if sorted(recorded_ops) != sorted(engine.operator_arity) else [])
        + ([['operators_digest', recorded_digest, digest]]
           if recorded_digest is not None and recorded_digest != digest else []))
    gates['ground_exact'] = _ground_rules_refused(engine, rules, mode)
    # no rule mentions an operator the mine does not mine (`_unmined`, from the sidecar's
    # per-length operator set)
    unmined = _unmined(params.get('operator_max_length'))
    gates['unmined'] = [[list(lhs), list(rhs)] for lhs, rhs in rules
                        if unmined & (set(lhs) | set(rhs))]
    if mode == 'permissive':
        gates['offered'] = _offered_pins_broken(rules_path, sidecar.get('offered'))
        # permissive includes strict: the file covers every rule of the strict file it was offered
        strict_rules = _offered_strict_rules(rules_path, sidecar.get('offered'))
        gates['covers_strict'] = (
            [['no pinned strict file to cover', None, None, None]] if strict_rules is None
            else _uncovered_strict_rules(engine, strict_rules))
    # What every rule's verdict rests on (proved, or evidence): the mine's record, one
    # entry per rule, and each entry judged again (`judge_bases`, as the mine judged it), so a
    # record whose labels were edited (`evidence` relabelled `proved`) fails by rule.
    basis = sidecar.get('basis')
    labels = basis.get('rules') if isinstance(basis, dict) else None
    judged_bases = (judge_bases(rules, mode, processes=judge_processes, warn_s=warn_s,
                                fail_s=judge_fail_s)
                    if isinstance(labels, list) and len(labels) == len(rules) else [])
    gates['basis'] = (
        [['the sidecar records no basis', None, None]] if not isinstance(labels, list) else
        ([['recorded for', len(labels), len(rules)]] if len(labels) != len(rules) else [])
        + [[list(lhs), list(rhs), b] for (lhs, rhs), b in zip(rules, labels)
           if b not in ('proved', 'evidence')]
        + [[list(lhs), list(rhs), b, now] for (lhs, rhs), b, now in zip(rules, labels, judged_bases)
           if b in ('proved', 'evidence') and b != now])
    report = {name: {'ok': not found, 'count': len(found), 'examples': found[:10]}
              for name, found in gates.items()}
    return {'file': rules_path, 'mode': mode, 'ok': all(g['ok'] for g in report.values()),
            # the libm the judge reads here beside the one the mine read (no gate: a host
            # difference is what a reader of a failing gate needs to know first)
            'libm': engine._libm_comparison(sidecar),
            'gates': report, 'overlaps_refused': overlaps_refused,
            'overlaps_refused_by': _overlap_refusal_counts(overlaps_refused),
            'overlaps_prefilter': overlaps_prefilter,
            'overlaps_undecided': overlaps_undecided,
            'overlaps_beyond_cell': len(beyond),
            'basis': ({b: labels.count(b) for b in ('proved', 'evidence')}
                      if isinstance(labels, list) else None)}


def _sidecar_prefilter(engine: Any, sidecar: dict) -> Callable | None:
    """The strict mint's row agreement on the rows the sidecar's mine read (`_prefilter_reading`),
    where the sidecar records rows drawn from its seed (`X.source`); None where it does not, and
    the overlap gate then demands every licensed completion."""
    from .verify._contract import mine_matrix
    params, rows = sidecar.get('params') or {}, sidecar.get('X') or {}
    if not str(rows.get('source', '')).startswith('seeded_mixture') or 'seed' not in params:
        return None
    n_vars = int(rows['cols'])
    X = mine_matrix(int(params['seed']), int(rows['rows']), n_vars,
                    bool(params.get('confirm', True)))
    return _prefilter_reading(engine, X, [f'x{i}' for i in range(n_vars)],
                              float(params['rtol']), float(params['atol']))


def _ground_rules_refused(engine: Any, rules: list, mode: str) -> list:
    """The ground rules of a file (``_is_ground``: no slot, no constant) the core's ground
    evaluator does not admit in ``mode`` (``_core.ground_rule_verdict``), each with the
    evaluator's readings ``(same_double, same_real_in_kind, reals, permissive)``. In ``strict`` a
    fully numeric rewrite holds where float64 gives both sides one double or the reals give both
    one value and float64's kinds agree; in ``permissive`` where the table's values agree at
    float resolution. A side the evaluator cannot read fails the gate."""
    from simplipy import _core
    arity = engine._effective_arity
    refused: list = []
    for lhs, rhs in rules:
        if not (_is_ground(lhs) and _is_ground(rhs)):
            continue
        verdict = _core.ground_rule_verdict(list(lhs), list(rhs), arity)
        if verdict is None:
            refused.append([list(lhs), list(rhs), 'unreadable'])
            continue
        same_double, same_real_in_kind, _, permissive = verdict
        holds = same_double or same_real_in_kind if mode == 'strict' else permissive
        if not holds:
            refused.append([list(lhs), list(rhs), list(verdict)])
    return refused


def _offered_strict_rules(rules_path: str, offered: Any) -> list | None:
    """The rules of the strict file the permissive file's sidecar pins (``offered``), read beside
    ``rules_path``; ``None`` where a pin is broken (``_offered_pins_broken``)."""
    if _offered_pins_broken(rules_path, offered):
        return None
    pin = offered['files']['strict']
    with open(os.path.join(os.path.dirname(os.path.abspath(rules_path)), pin['file'])) as file:
        return [(tuple(lhs), tuple(rhs)) for lhs, rhs in json.load(file)]


def _offered_pins_broken(rules_path: str, offered: Any) -> list:
    """What breaks the permissive file's ``offered`` pins (empty when they hold): the
    sidecar must pin the strict file, by name and sha256, and it must lie beside ``rules_path``
    with exactly those bytes."""
    if not isinstance(offered, dict) or not isinstance(offered.get('files'), dict):
        return [['the permissive mine was offered no strict file', None, None]]
    broken: list = []
    for file_key in ('strict',):
        pin = offered['files'].get(file_key)
        if not isinstance(pin, dict) or not pin.get('file') or not pin.get('sha256'):
            broken.append([file_key, 'no pin', None])
            continue
        path = os.path.join(os.path.dirname(os.path.abspath(rules_path)), pin['file'])
        if not os.path.exists(path):
            broken.append([file_key, 'missing', path])
            continue
        with open(path, 'rb') as file:
            digest = hashlib.sha256(file.read()).hexdigest()
        if digest != pin['sha256']:
            broken.append([file_key, 'sha256', path])
    return broken


def cross_mode_complexity(engine: Any, tokens: Any, mode: Any) -> int:
    """The price of an answer of ``mode`` on a scale shared by both modes.

    Each mode's own :meth:`~simplipy.SimpliPyEngine.complexity` prices that mode's
    reading, so prices in different modes are not comparable. This compares answers of
    different modes in one declared reading instead: ``tokens`` (the answer as a prefix
    token list, explicit or tagged) is parsed as ``mode`` reads it and priced, certified,
    in strict's canon. ``mode`` is ``'strict'``, ``'permissive'`` or a
    :class:`~simplipy.Mode` member. Returns the price in
    milli-bits, the unit of :meth:`~simplipy.SimpliPyEngine.complexity`.
    """
    from .engine import _RULE_MODE, _coerce_mode
    return int(engine._core.ac_complexity_certified(list(tokens), 'default', rule_mode=_RULE_MODE[_coerce_mode(mode)]))


def assert_permissive_dominates(engine: Any, expressions: Any) -> list:
    """`permissive` must be at least as capable as `strict`, on every expression.

    Stated as behaviour, not as a set identity between the files (which measures spelling
    overlap: each mode's constructor performs what its file then omits): for every
    expression, permissive's answer costs no more than strict's answer as permissive reads
    it, both priced by :func:`cross_mode_complexity`. Strict's answer is read by permissive's
    constructors rather than taken as strict spells it: a product strict keeps for a premise
    of its own (a zero's sign it reads) is the expanded polynomial permissive writes
    (`x1*(x1 + 1)` beside a sum whose zero sign strict reads is `x1^2 + x1` to permissive),
    which costs more on strict's yardstick and is no simplification permissive misses. A
    permissive answer without a value (NaN: the expression has no value in the reals, such as
    a division by zero however it is written) is not priced: strict's answer then holds
    float64's value (`1/(0*x)` is `inf/x` to float64), which permissive does not share.
    Nor is a literal strict writes as float64's step-rounded double: where the two answers are
    one tree and every literal they differ in is, on strict's side, neither of the two doubles around the exact value permissive lands
    (:func:`_strict_literals_outside_the_bracket`), strict holds numpy's rounding of the
    operations, which permissive does not share (`1/2*8.854e-12*2.99792458e8*8*3.1415926535897/3`
    is exactly 0.0111185673179680612935...; strict writes numpy's 0.01111856731796806, 1.2 units in
    the last place below it, permissive 0.011118567317968061). Nor is a row whose strict answer
    rests on a step of the tier ``strict`` (:func:`_strict_answer_rests_on_a_strict_step`): its
    float64 truth rests on a division by an exact zero, which permissive does not inherit.
    Returns the violations, empty when the property holds, each with the three prices
    (``strict``, ``permissive`` and ``strict_as_permissive``). A row on which a mode raises or
    an answer cannot be priced is a violation too, reported with its error: a crash never
    reads as dominance.
    """
    from .engine import UNBOUNDED, Mode
    bad: list[dict[str, Any]] = []
    for expr in expressions:
        try:
            strict = engine.simplify(list(expr), mode=Mode.strict, effort=UNBOUNDED)
            permissive = engine.simplify(list(expr), mode=Mode.permissive, effort=UNBOUNDED)
            mu = {'strict': cross_mode_complexity(engine, strict, Mode.strict),
                  'permissive': cross_mode_complexity(engine, permissive, Mode.permissive),
                  'strict_as_permissive': cross_mode_complexity(engine, strict, Mode.permissive)}
        except Exception as error:  # reported as a violation below, never skipped
            bad.append({'expression': list(expr), 'error': f'{type(error).__name__}: {error}'})
            continue
        # A permissive answer without a value is no price to compare: the expression has none
        # in the reals, and strict's answer holds float64's value (an infinity from a division
        # by zero), which permissive does not share.
        if permissive != ['float("nan")'] and mu['permissive'] > mu['strict_as_permissive']:
            try:
                exempt = _strict_literals_outside_the_bracket(engine, expr, strict, permissive) \
                    or _strict_answer_rests_on_a_strict_step(engine, expr)
            except Exception:  # an unreadable row is no exemption: the violation stands
                exempt = False
            if not exempt:
                bad.append({'expression': list(expr), 'mu': mu})
    return bad


def _strict_answer_rests_on_a_strict_step(engine: Any, expr: Any) -> bool:
    """The dominance exemption for the tier ``strict``: does strict's answer rest on a step of
    the tier ``strict``, one whose float64 truth rests on a division by an exact zero, which
    permissive reads as no value and so does not inherit? Each rule step strict's walk fired (its instance,
    ``_core.ac_simplify_fires``) is judged; one of tier ``strict`` exempts the row: strict's
    ``-log(x1)/2 -> log(1/x1^(1/2))`` (+inf on both sides at x1 = 0 in float64, where 0^(-1/2) has
    no value in permissive) against permissive's ``-log(x1)/2``."""
    from .verify import _judgment, effective_tier
    from .engine import _UNBOUNDED_WIRE
    _answer, fires = engine._core.ac_simplify_fires(list(expr), explore_budget=_UNBOUNDED_WIRE,
                                                    rule_mode='default')
    return any(effective_tier(_judgment(list(lhs), list(rhs))) == 'strict' for lhs, rhs in fires)


_FLOAT_LITERAL = re.compile(r'^[-+]?(\d+\.\d*|\.\d+|\d+\.?\d*[eE][-+]?\d+)$')


def _strict_literals_outside_the_bracket(engine: Any, expr: Any, strict: Any, permissive: Any) -> bool:
    """The dominance exemption for float64's rounding: are strict's and permissive's answers one
    tree whose differing literals are, wherever permissive's is the dearer, on strict's side
    neither of the two doubles around the exact value permissive landed (its fold log,
    `_core.ac_simplify_trace`: a literal landed from its exact value, a sum or a product of
    literals, or a fully numeric part valued by the table at 60 digits; a literal no landing wrote
    is the exact value permissive's exact arithmetic computed, its own decimal)? Permissive may
    write either of those two doubles (it agrees with the reals at float resolution); a strict
    double outside them is float64's rounding of the operations one at a time, which
    permissive does not share. `False` for another tree, for any dearer permissive literal whose
    strict counterpart is one of the two doubles, and where no pair needs the exemption.
    """
    import math
    import mpmath
    from . import _core
    from .verify import _contract
    strict, permissive = list(strict), list(permissive)
    if len(strict) != len(permissive):
        return False
    pairs = [(s, p) for s, p in zip(strict, permissive) if s != p]
    if not pairs or not all(_FLOAT_LITERAL.match(s) and _FLOAT_LITERAL.match(p) for s, p in pairs):
        return False
    from .engine import _UNBOUNDED_WIRE
    _answer, _fires, folds = engine._core.ac_simplify_trace(list(expr), explore_budget=_UNBOUNDED_WIRE,
                                                            rule_mode='permissive')
    arity = dict(_contract.ARITY)
    exact: dict[float, list] = {}
    with mpmath.workdps(60):
        for op, operands, written in folds:
            if len(written) != 1 or not _FLOAT_LITERAL.match(written[0]) or not operands:
                continue
            if op in ('literal', 'ground') and len(operands) == 1:
                tokens = list(operands[0])
            elif op in ('*', '+'):
                tokens = [op] * (len(operands) - 1) + [t for o in operands for t in o]
            else:
                continue
            spec, unresolved, *_rest = _core.TableExpr(tokens, [], arity).eval_real([], 60)
            if unresolved or spec[0] in ('nan', 'inf'):
                continue
            exact.setdefault(abs(float(written[0])), []).append(abs(_contract._from_spec(spec)))
        exempted = False
        for s, p in pairs:
            # a literal whose permissive spelling is no dearer than strict's needs no exemption
            if cross_mode_complexity(engine, [p.lstrip('-+')], 'permissive') <= \
                    cross_mode_complexity(engine, [s.lstrip('-+')], 'permissive'):
                continue
            exempted = True
            # a literal no landing wrote holds the exact value permissive computed (its arithmetic
            # between literals is exact, and every landing is logged): its own decimal
            values = exact.get(abs(float(p))) or [abs(mpmath.mpf(p))]
            ds = abs(float(s))
            for value in values:
                y = float(value)
                around = {y}
                if value > y:
                    around.add(math.nextafter(y, math.inf))
                elif value < y:
                    around.add(math.nextafter(y, -math.inf))
                if ds in around:
                    return False
    return exempted
