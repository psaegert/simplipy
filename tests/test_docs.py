"""Every table the documentation publishes says how to read each of its columns.

A reader comparing two rows needs to know which way a column is better: ↑ higher is better,
↓ lower is better, → a target (`→ 0`), or a note that the column describes rather than scores
(`info only`, `must be ...`, `none best`). A table whose rows are measures of different
directions states the objective in each row, and its value columns say so (`the row's
objective`).

The test reads every table of the pages under docs/ (recursively), README.md and SECURITY.md --
a table's header row is the line directly above its delimiter line (`|---|---|`) -- and requires
one of those markers in every column header. CHANGELOG.md is not read: its sections record what
each release said, and are kept as they were published.
"""
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: The words that state a column's objective; a header must contain one of them.
OBJECTIVES = ('↑', '↓', '→', 'info only', 'must be', 'none best', "the row's objective")

#: The fewest tables the pages hold: a reading that finds fewer has stopped reading them.
MIN_TABLES = 30

#: A table's delimiter line: one cell of hyphens per column, each with an optional colon either side.
_DELIMITER = re.compile(r'^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$')


def pages() -> list[str]:
    """The pages the test reads, relative to the repository: README.md, SECURITY.md and every
    markdown page under docs/."""
    found = ['README.md', 'SECURITY.md']
    for root, dirs, files in os.walk(os.path.join(REPO, 'docs')):
        dirs.sort()
        found += sorted(os.path.relpath(os.path.join(root, name), REPO)
                        for name in files if name.endswith('.md'))
    return found


def cells(row: str) -> list[str]:
    """A table row's cells, split at each `|` not escaped as `\\|`, the outer pipes dropped."""
    row = row.strip()
    row = row[1:] if row.startswith('|') else row
    row = row[:-1] if row.endswith('|') and not row.endswith('\\|') else row
    return [cell.strip() for cell in re.split(r'(?<!\\)\|', row)]


def tables(text: str) -> list[tuple[int, list[str], list[list[str]]]]:
    """Every table of a markdown page outside a fenced code block: the line number of its
    header row (from 1), the header's cells and each body row's cells."""
    lines = text.split('\n')
    found, fenced = [], False
    for i, line in enumerate(lines):
        if line.lstrip().startswith(('```', '~~~')):
            fenced = not fenced
            continue
        if fenced or i == 0 or '|' not in line or not _DELIMITER.match(line):
            continue
        body = []
        for row in lines[i + 1:]:
            if '|' not in row:
                break
            body.append(cells(row))
        found.append((i, cells(lines[i - 1]), body))
    return found


def unstated(header: list[str], body: list[list[str]]) -> list[str]:
    """The column headers of one table that state no objective. A column with an empty header
    and no value in any row (the spacer between two halves of a table set side by side) holds
    nothing to read, and so has nothing to state."""
    missing = []
    for k, name in enumerate(header):
        if any(word in name for word in OBJECTIVES):
            continue
        if not name and all(not (row[k] if k < len(row) else '') for row in body):
            continue
        missing.append(name)
    return missing


def test_every_table_column_states_its_objective() -> None:
    read, failures = 0, []
    per_page = {}
    for page in pages():
        with open(os.path.join(REPO, page), encoding='utf-8') as fh:
            found = tables(fh.read())
        per_page[page] = len(found)
        read += len(found)
        for line, header, body in found:
            missing = unstated(header, body)
            if missing:
                failures.append(f'{page}:{line}: {missing}')
    # The reading reaches every kind of page it names: the two at the repository's root and the
    # verify guide's tier table, which the code renders.
    assert per_page['README.md'] and per_page['SECURITY.md'], per_page
    assert per_page[os.path.join('docs', 'guides', 'verify.md')], per_page
    assert read >= MIN_TABLES, f'only {read} tables read (fewer than {MIN_TABLES}): {per_page}'
    assert not failures, (f'{len(failures)} of {read} tables have a column header stating no '
                          'objective (' + ', '.join(OBJECTIVES) + '):\n' + '\n'.join(failures))


@pytest.mark.parametrize('page, missing', [
    # a header with no objective fails, the others in the same row pass
    ('| name | time ↓ | share → 1 |\n|---|---:|---:|\n| a | 1 s | 0.9 |\n', [['name']]),
    ('| a (info only) | b must be ≥ 0 | c (none best) | d (the row\'s objective) |\n'
     '| :--- | :---: | ---: | - |\n| x | 1 | 2 | 3 |\n', [[]]),
    # an empty header passes only where no row has a value in its column
    ('| x (info only) | | y (info only) |\n|---|---|---|\n| 1 | | 2 |\n', [[]]),
    ('| x (info only) | | y (info only) |\n|---|---|---|\n| 1 | 9 | 2 |\n', [['']]),
    # an escaped pipe stays inside its cell; a table in a fenced block is code, not read
    ('| a \\| b | c ↑ |\n|---|---|\n| 1 | 2 |\n', [['a \\| b']]),
    ('```\n| a | b |\n|---|---|\n```\n', []),
])
def test_the_reading_fails_a_header_without_an_objective(page, missing) -> None:
    assert [unstated(header, body) for _, header, body in tables(page)] == missing
