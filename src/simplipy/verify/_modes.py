"""THE JUDGE'S MODES: their names and the core's names of their rule sets.

The mode that preserves what the deployed float64 evaluator computes is ``strict``; it was named
``f64`` before 0.15, and its rule-file entries (``rule_mode=``) used ``'default'``. Both old names
were removed in 0.16 and raise, as the engine's ``Mode`` does. Names that describe float64's
arithmetic rather than the mode (``f64_bar``, ``f64_measure``, ``realised_float64``, the f64 lane)
keep their names."""
from typing import Any

#: The modes, in the order every table lists them.
MODES = ('strict', 'permissive')

#: Each mode's rule set as the core names it (``rule_mode=``).
RULE_MODES = {'strict': 'default', 'permissive': 'permissive'}


def judge_mode(mode: Any) -> str:
    """THE JUDGE'S NAME OF A MODE, ``'strict'`` or ``'permissive'``: one of those names in any
    case, or a :class:`~simplipy.Mode` member (read by its name). Anything else raises, as the
    engine's mode coercion raises (the retired ``'real'`` with its retirement message)."""
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key in MODES:
            return key
    from ..engine import _coerce_mode
    return str(_coerce_mode(mode).name)


def engine_mode(mode: Any) -> Any:
    """The engine's :class:`~simplipy.Mode` member of a judge mode (`judge_mode`), for a call into
    the engine or the miner."""
    from ..engine import Mode
    return Mode[judge_mode(mode)]

