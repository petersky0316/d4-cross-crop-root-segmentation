#!/usr/bin/env python3
"""Per-budget / per-column tallies of the published contrast table.

countaudit.py validates (WIN, ns, LOSE) triples and "x of y" pairs against cellcount.py output, but
cellcount prints only whole-contrast totals plus the budget *list* a column touches. Prose that
subdivides a contrast by budget ("g40 3 WIN / 3 ns") is therefore outside both auditors; this prints
those sub-tallies, and optionally every receipted cell, from the same parsed rows so no such figure
is hand-counted.

Usage: python budget_tally.py [--cells] <contrast name> [...]
Table path: $D4_TABLES, else ../../d4_paper_tables.md
"""
import os
import re
import sys
from collections import defaultdict

argv = [a for a in sys.argv[1:] if a != '--cells']
SHOW = '--cells' in sys.argv[1:]
TABLES = os.environ.get(
    'D4_TABLES',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'd4_paper_tables.md'))

rows = []
budget = seed = None
HEADERS = []
for ln in open(TABLES, encoding='utf-8'):
    m = re.match(r'### budget (\S+) .* seed (\d) .*paired contrasts', ln)
    if m:
        budget, seed = m.group(1), int(m.group(2))
        HEADERS = []
        continue
    if ln.startswith('| contrast'):
        for h in [c.strip() for c in ln.strip().strip('|').split('|')][1:]:
            col, conv = h.split()
            HEADERS.append((col, conv))
        continue
    if not ln.startswith('| `'):
        continue
    cells = [c.strip() for c in ln.strip().strip('|').split('|')]
    name = cells[0].strip('`')
    if '−' not in name:
        continue
    assert len(cells) - 1 == len(HEADERS), (name, cells, HEADERS)
    for i, (col, conv) in enumerate(HEADERS):
        cell = cells[1 + i]
        tok = cell.split()
        v = tok[0] if tok and not cell.startswith('—') else None
        verdict = ('n/a' if cell.startswith('n/a') else
                   'absent' if cell.startswith('—') else
                   tok[2] if len(tok) > 2 else '?')
        try:
            val = float(v)
        except (TypeError, ValueError):
            val = None
        rows.append((name, budget, seed, col, conv, verdict, val))

assert argv, 'pass at least one contrast name'
print(f'parsed {len(rows)} contrast cells from {TABLES}')
for name in argv:
    g = [r for r in rows if r[0] == name]
    assert g, f'no rows for contrast {name!r}'
    print(f'\n== {name} : {len(g)} pooled cells ==')
    for col in ('coarse', 'main', 'lat'):
        c = [r for r in g if r[3] == col]
        if not c:
            continue
        per = defaultdict(lambda: defaultdict(int))
        for r in c:
            per[r[1]][r[5]] += 1
        parts = []
        for b in sorted(per, key=lambda x: int(x.lstrip('g'))):
            d = per[b]
            if not any(k != 'n/a' for k in d):
                parts.append(f'{b} all n/a')
                continue
            parts.append(f"{b} {d['WIN']}/{d['ns']}/{d['LOSE']}"
                         + (f"/{d['absent']}abs" if d['absent'] else '')
                         + (f"/{d['n/a']}na" if d['n/a'] else ''))
        print(f'  {col:6s} ' + '  '.join(parts) + '   (WIN/ns/LOSE over both conventions)')
    if SHOW:
        by = defaultdict(list)
        for r in g:
            if r[5] in ('WIN', 'LOSE', 'ns'):
                by[(r[3], r[2])].append(r)
        for k in sorted(by):
            print(f'  {k[0]} seed {k[1]}: ' + ' | '.join(
                f'{r[1]}/{r[4]} {r[5]} {r[6]:+.4f}' for r in by[k]))
