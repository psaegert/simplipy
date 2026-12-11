"""Fill the benchmark's numbers into README.md and docs/guides/simplify.md from its summary.

Every number the README's "Performance" section and the simplify guide's benchmark text state
comes from ``benchmarks/ecdf_vs_sympy_summary.json``, the summary ``ecdf_vs_sympy.py`` writes:
the templates in ``benchmarks/text/`` hold the text with placeholders, and this script renders
them into the documents, each template replacing one region.

Placeholders:
  {{a.b.c}}         the value at that key path of the summary (keys split on '.')
  {{a.b.c:SPEC}}    formatted with a Python format spec (``.3f``, ``.1%``, ``,d``, ``,.0f``),
                    or ``pct``: a share as a percent with the digits its size needs
                    (12.3%, 0.04%, 0.003%, 0.0%)
  {{@name}}         a block this script renders from the summary (``judge_table``,
                    ``judge_undecided_table``, ``judge_examples``, ``judge_scope``)
A key the summary lacks is an error: nothing is written.

Usage: fill_benchmark_text.py [--from DIR] [--summary PATH] [--check]
  --from DIR      a run's output directory: copy its summary to benchmarks/ and its five figure
                  panels to docs/assets/benchmarks/ first, then fill from that summary
  --summary PATH  the summary to fill from (default: benchmarks/ecdf_vs_sympy_summary.json)
  --check         print the filled regions and change no file
"""
import argparse
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SUMMARY = os.path.join(HERE, 'ecdf_vs_sympy_summary.json')
FIGURES = ('ecdf_readme.png', 'ecdf_unmasked.png', 'ecdf_masked_raw.png', 'ecdf_external.png',
           'ecdf_effort_sweep.png')
FIGDIR = os.path.join(REPO, 'docs', 'assets', 'benchmarks')

#: A note left above a paragraph to re-measure, one comment (it never spans two).
_NOTE = r'(?:<!-- TO BE RE-MEASURED(?:(?!-->).)*-->\n)?'
#: (document, template, region): each region matches exactly once; the template's rendering
#: replaces the region's first group.
REGIONS = (
    ('README.md', 'readme_performance.md',
     re.compile(r'^# Performance\n(.*?)(?=^# Development\n)', re.M | re.S)),
    ('docs/guides/simplify.md', 'guide_search_budget.md',
     re.compile(rf'^({_NOTE}What the search buys.*?\n\n)'
                r'(?=Every guarantee above survives any budget)', re.M | re.S)),
    ('docs/guides/simplify.md', 'guide_benchmark.md',
     re.compile(rf'^({_NOTE}The published benchmark.*)\Z', re.M | re.S)),
)

CORPUS_NAME = {'unmasked': 'SR prior, unmasked', 'masked': 'SR prior, masked',
               'external': 'external set'}
PROSE_NAME = {'unmasked': 'unmasked SR prior', 'masked': 'masked SR prior',
              'external': 'external set'}
ARM_NAME = {'sympy': 'SymPy', 'strict': 'SimpliPy strict (default)',
            'permissive': 'SimpliPy permissive'}


def lookup(summary, path):
    """The value at a key path; a list is indexed by a number (``...unmasked/strict.0``)."""
    value = summary
    for key in path.split('.'):
        if isinstance(value, list) and key.isdigit() and int(key) < len(value):
            value = value[int(key)]
        elif isinstance(value, dict) and key in value:
            value = value[key]
        else:
            raise KeyError(f'the summary has no {path!r} (missing {key!r})')
    return value


def pct(share):
    """A share as a percent with the digits its size needs."""
    p = share * 100
    if p == 0:
        return '0.0%'
    for digits, floor in ((1, 0.1), (2, 0.01), (3, 0.0)):
        if p >= floor:
            return f'{p:.{digits}f}%'


def fmt(value, spec):
    if spec is None:
        return str(value)
    if spec == 'pct':
        return pct(value)
    return format(value, spec)


def judge_table(summary):
    """The judge's counts per corpus, answers and mode: every cell a value."""
    counts = lookup(summary, 'judge.counts')
    rows = ['| corpus (info only) | answers by (info only) | reading (info only) | answers (info only) '
            '| unchanged (info only) | allowed ↑ | refused ↓ | refused, value changed at a named point¹ ↓ '
            '| undecided (info only) | censored, not judged (info only) |',
            '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for corpus in ('unmasked', 'masked', 'external'):
        for arm in ('sympy', 'strict', 'permissive'):
            for mode in ('strict', 'permissive'):
                c = counts[corpus][arm][mode]
                rows.append(
                    f"| {CORPUS_NAME[corpus]} | {ARM_NAME[arm]} | `{mode}` | {c['answers']:,} | "
                    f"{c['unchanged']:,} ({pct(c['unchanged_share'])}) | "
                    f"{c['allowed']:,} ({pct(c['allowed_share'])}) | "
                    f"{c['refused']:,} ({pct(c['refused_share'])}) | "
                    f"{c['refused_value_change_not_fold']:,} "
                    f"({pct(c['refused_value_change_not_fold_share'])}) | "
                    f"{c['undecided']:,} ({pct(c['undecided_share'])}) | {c['censored']:,} |")
    return '\n'.join(rows)


#: The undecided answers' reasons as the summary records them (``undecided_by_reason``:
#: 'timeout', 'error', 'no answer (VERDICT)', 'refused fail-closed (VERDICT)', VERDICT the
#: judge's own name), grouped by what kept the judge from deciding, in plain words.
UNDECIDED_GROUPS = (('timeout', 'ran past the time limit'),
                    ('fit', "no values found for the answer's constants"),
                    ('measure', 'region check not finished'),
                    ('other', 'other'))


def undecided_groups(c):
    """An undecided count split by ``UNDECIDED_GROUPS``: a timeout; the judge's NO-WITNESS (no
    witness values for the answer's constants); its UNDECIDED-MEASURE (the interval check of a
    region not finished); anything else (an error, an unreadable rewrite, another verdict with
    no answer). The groups add up to the undecided count."""
    out = dict.fromkeys([key for key, _ in UNDECIDED_GROUPS], 0)
    for reason, n in c['undecided_by_reason'].items():
        key = ('timeout' if reason == 'timeout' else 'fit' if 'NO-WITNESS' in reason
               else 'measure' if 'UNDECIDED-MEASURE' in reason else 'other')
        out[key] += n
    if sum(out.values()) != c['undecided']:
        raise KeyError(f"the undecided reasons {c['undecided_by_reason']} do not add up to "
                       f"{c['undecided']}")
    return out


def judge_undecided_table(summary):
    """The undecided answers per corpus, answers and mode, by reason: every cell a value."""
    counts = lookup(summary, 'judge.counts')
    head = ' | '.join(f'{label} (info only)' for _, label in UNDECIDED_GROUPS)
    rows = [f'| corpus (info only) | answers by (info only) | reading (info only) | undecided (info only) '
            f'| {head} |',
            '|---|---|---|---:|' + '---:|' * len(UNDECIDED_GROUPS)]
    for corpus in ('unmasked', 'masked', 'external'):
        for arm in ('sympy', 'strict', 'permissive'):
            for mode in ('strict', 'permissive'):
                c = counts[corpus][arm][mode]
                parts = undecided_groups(c)
                cells = ' | '.join(f'{parts[key]:,}' for key, _ in UNDECIDED_GROUPS)
                rows.append(f"| {CORPUS_NAME[corpus]} | {ARM_NAME[arm]} | `{mode}` | "
                            f"{c['undecided']:,} | {cells} |")
    return '\n'.join(rows)


def judge_examples(summary):
    """The refused SymPy answers the summary carries (each one whose value changes at a point the
    judge named), each with that point and both sides' doubles."""
    lines = []
    for ex in lookup(summary, 'judge.examples'):
        wit = ex['witness']
        at = ', '.join(f'{k} = {v!r}' for k, v in sorted(wit['at'].items()))
        fitted = wit.get('answer_constants') or []
        if fitted:
            at += (", the answer's constants fitted to "
                   + ', '.join(repr(v) for v in fitted))
        said = {'allowed': 'allows it', 'refused': 'refuses it too',
                'undecided': 'reaches no decision on it'}[ex['permissive']]
        how = '; its roots as the powers SymPy received' if ex.get('bridged') else ''
        lines.append(f"- `{ex['input']}` → `{ex['sympy']}` ({PROSE_NAME[ex['corpus']]}{how}; "
                     f"`permissive` {said}): at {at} the input is "
                     f"`{wit['input_f64']!r}` and SymPy's answer "
                     f"`{wit['sympy_f64']!r}` in float64.")
    if not lines:
        raise KeyError('the summary carries no refused example')
    return '\n'.join(lines)


def judge_scope(summary):
    """Which rows the judge read: every row, or the pre-registered random sample."""
    sample = lookup(summary, 'judge.meta.sample')
    if not sample:
        return 'every row of the three corpora'
    rows = lookup(summary, 'meta.rows')
    parts = [f"{sample['k']:,} of the {n:,} rows of the {PROSE_NAME[c]}"
             if sample['k'] < n else f"all {n:,} rows of the {PROSE_NAME[c]}"
             for c, n in rows.items()]
    return (f"a random sample drawn before the judgment (seed {sample['seed']}, the same rows for "
            f"every arm): {', '.join(parts)}")


BLOCKS = {'judge_table': judge_table, 'judge_examples': judge_examples,
          'judge_scope': judge_scope, 'judge_undecided_table': judge_undecided_table}
PLACEHOLDER = re.compile(r'\{\{(@?)([A-Za-z0-9_./-]+)(?::([^}]+))?\}\}')


def render(template, summary):
    def one(m):
        block, path, spec = m.groups()
        if block:
            return BLOCKS[path](summary)
        return fmt(lookup(summary, path), spec)
    return PLACEHOLDER.sub(one, template)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--from', dest='src', default=None,
                        help="a run's output directory: copy its summary and figures in first")
    parser.add_argument('--summary', default=SUMMARY)
    parser.add_argument('--check', action='store_true',
                        help='print the filled regions and change no file')
    args = parser.parse_args()

    summary_path = args.summary
    if args.src:
        src_summary = os.path.join(args.src, 'ecdf_vs_sympy_summary.json')
        missing = [p for p in [src_summary] + [os.path.join(args.src, f) for f in FIGURES]
                   if not os.path.exists(p)]
        if missing:
            sys.exit(f'the run directory lacks {missing}')
        summary_path = src_summary
    with open(summary_path) as fh:
        summary = json.load(fh)
    if lookup(summary, 'judge.void'):
        sys.exit('the summary records a failed judge gate: the measurement is void')

    docs = {}
    for doc, template, region in REGIONS:
        path = os.path.join(REPO, doc)
        text = docs.get(path)
        if text is None:
            with open(path) as fh:
                text = fh.read()
        found = list(region.finditer(text))
        if len(found) != 1:
            sys.exit(f'{doc}: the region for {template} matches {len(found)} times, not once')
        with open(os.path.join(HERE, 'text', template)) as fh:
            filled = render(fh.read(), summary)
        start, end = found[0].span(1)
        docs[path] = text[:start] + filled + text[end:]
        if args.check:
            print(f'===== {doc} <- {template}\n{filled}')
    if args.check:
        return
    if args.src:
        shutil.copy2(summary_path, SUMMARY)
        for f in FIGURES:
            shutil.copy2(os.path.join(args.src, f), os.path.join(FIGDIR, f))
        print(f'copied the summary and {len(FIGURES)} figures from {args.src}')
    for path, text in docs.items():
        with open(path, 'w') as fh:
            fh.write(text)
        print(f'filled {os.path.relpath(path, REPO)}')


if __name__ == '__main__':
    main()
