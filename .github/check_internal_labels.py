"""Refuse internal development labels in the public tree.

The repository is read by people outside the project: every name and message in it must be
something a reader can look up in the documentation, or understand as it stands. A label that
only means something inside the development process (a ticket number, a numbered ruling, a data
row's id, a short letter-and-number code in a message or a test name) is replaced by what it
stands for. This hook names the shapes such labels take; it spells none of them.

Usage: check_internal_labels.py FILE... (pre-commit passes the staged files; ``--all-files``
passes every tracked one). Exits 1 and prints each hit as ``file:line: [match] what it is``.

CHANGELOG.md is read only from its top down to the first section older than 0.15.0: the older
sections record what earlier releases said, and are kept as they were published.
"""
import re
import sys

#: (what it is, pattern). Shapes only.
PATTERNS = [
    ('a ticket number', r'(?<![A-Za-z0-9])[Ff][Xx]-?\d{2,}'),
    ('a numbered ruling', r'\b[Rr]ulings? \d+'),
    ('a numbered audit, task or decision',
     r'\b(?:[Aa]udit|[Tt]ask|[Dd]ecision|[Tt]icket|[Rr]uling) #?[A-Z]{0,2}\d+(?:\.\d+)?\b'),
    ('a data row named by its index', r'\b(?:pred|gt) ?\d{3,}\b|(?<![A-Za-z])[Rr]ow\d{2,}|(?<=[a-z])Row\d{2,}'),
    ('a quoted decision of the maintainer',
     r'\b[Oo]wner[- ](?:resolved|ruling|rulings|decision|decided|clarification)\b'
     r'|\(owner,? (?:\d{4}-\d\d|same|ruling|decision)'),
    ('a development phase', r'(?<![A-Za-z])[Pp]hase_?\d|\bplan phase \d'),
    # A capital letter and one or two digits. The documentation's own labels are left alone:
    # docs/formal.md's E, G, I, L and T families. A C is a fitted constant or the C standard.
    ('a short label leading a message', r'(?<=[\'"])(?![CEGILT]\d)[A-Z]\d{1,2}: '),
    ('a short label in parentheses',
     r'(?<![\w(])\((?![CEGILT]\d)[A-Z]\d{1,2}[a-z]?(?:(?:, ?|/| and )[A-Z]\d{1,2}[a-z]?)*\)'),
    ('a short label in a test name', r'\b(?:Test|test_)(?!F64)[A-Z]\d+'),
    # (`x10` is a variable, `f64` a type, `p50` a percentile.)
    ('a short label inside a name', r'(?<=_)(?!x\d|p\d\d_|[fiu](?:8|16|32|64|128)_)[a-z]\d{2,3}(?=_)'),
]

#: (file, exact match, why it stays). Each entry is one file and one match.
ALLOWED = [
    ('rust/numeric/xsf/amos.rs', 'l160',
     "a statement label of the AMOS Fortran source, which the port keeps to be read beside it"),
]

_COMPILED = [(what, re.compile(p)) for what, p in PATTERNS]
_SECTION = re.compile(r'^## .*?\b(\d+)\.(\d+)\.(\d+)')


def _changelog_end(lines: list[str]) -> int:
    """The index of the first CHANGELOG line past the sections this hook reads."""
    for i, line in enumerate(lines):
        m = _SECTION.match(line)
        if m and (int(m.group(1)), int(m.group(2))) < (0, 15):
            return i
    return len(lines)


def check(path: str) -> list[str]:
    try:
        with open(path, encoding='utf-8') as f:
            lines = f.read().splitlines()
    except (UnicodeDecodeError, OSError):
        return []
    name = path.replace('\\', '/')
    name = name[2:] if name.startswith('./') else name
    if name == 'CHANGELOG.md':
        lines = lines[:_changelog_end(lines)]
    allowed = {m for f, m, _ in ALLOWED if f == name}
    hits = []
    for n, line in enumerate(lines, 1):
        for what, rx in _COMPILED:
            for m in rx.finditer(line):
                if m.group(0) not in allowed:
                    hits.append(f'{name}:{n}: [{m.group(0)}] {what}')
    return hits


def main(argv: list[str]) -> int:
    hits = [h for path in argv for h in check(path)]
    for h in hits:
        print(h)
    if hits:
        print(f'{len(hits)} internal label(s): say what each stands for instead '
              '(see .github/check_internal_labels.py).')
    return 1 if hits else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
