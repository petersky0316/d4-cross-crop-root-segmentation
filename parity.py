#!/usr/bin/env python
"""Parity matrix: one subject arm vs the reference set, both ckpt conventions.

Subject and column are env knobs (SUBJ / COL) and default to the historical `coarsemix`/`coarse` pair, so
existing invocations reproduce bit-for-bit while the same quotability gates serve every arm pair.

This is the campaign's only robust positive, so the table is generated rather than assembled by
hand: a cell counts only when BOTH sides pass the same quotability predicate used by selgain.py
(own DONE receipt, and for the endpoint side a genuine ckpt="final" re-score). Prints the sign,
whether the 191-group bootstrap CI excludes 0, and the bandwidth over quotable cells, so the
write-up can quote an interval instead of the larger convention.
Usage: python parity.py
"""
import json
import os
import re
import sys

import numpy as np

D4 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D4)
NGS = [int(x) for x in os.environ.get('NGS', '15 40 80 125').split()]
SEEDS = [int(x) for x in os.environ.get('SEEDS', '0 1 2').split()]
COL = os.environ.get('COL', 'coarse')
SUBJ = os.environ.get('SUBJ', 'coarsemix')
REFS = ['scratch', 'fullref', 'fullref200', 'hiermix', 'genpt', 'srcpt_finetune']

done = set()
for line in open(f'{D4}/logs/m2.log'):
    m = re.match(r'\[\S+\]\s+DONE\s+(\S+)', line.strip())
    if m:
        done.add(m.group(1))


def rn(arm, ng, s):
    if arm == 'fullref':
        return f'm2_fullref_b1.0_s{s}'
    if arm == 'fullref200':
        # budget-free reference: the same run dir answers every budget row -- dedup before counting
        return f'm2_fullref200_b1.0_s{s}'
    if arm in ('abNohier_s1t1',):
        return f'm2_abNohier_g{ng}_s{s}t1'
    return f'm2_{arm}_g{ng}_s{s}'


def ok(r, sfx):
    head = f'{D4}/runs/{r}/eval_test{sfx}.json'
    if not os.path.exists(head):
        return False
    if (r if sfx == '' else 'ckptfinal_' + r) not in done:
        return False
    return True if sfx == '' else json.load(open(head)).get('ckpt') == 'final'


def pgroup(r, sfx):
    p = f'{D4}/runs/{r}/eval_test{sfx}_per_img.json'
    if not os.path.exists(p):
        return None
    g = {}
    for row in json.load(open(p)):
        if row.get(COL) is not None:
            g.setdefault(row['group'], []).append(row[COL])
    return {k: float(np.mean(v)) for k, v in g.items()}


def pair(a, b, sfx):
    ga, gb = pgroup(a, sfx), pgroup(b, sfx)
    if ga is None or gb is None:
        return None
    ks = sorted(set(ga) & set(gb))
    if len(ks) < 3:
        return None
    d = np.array([ga[k] - gb[k] for k in ks])
    rg = np.random.default_rng(13)
    bs = np.array([d[rg.integers(0, len(d), len(d))].mean() for _ in range(5000)])
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(d)


for sfx, conv in (('', 'best (pre-registered)'), ('.final', 'final (selection-neutral)')):
    print(f'\n=== {SUBJ} - X on {COL}, {conv} convention ===')
    for ref in REFS:
        vals = []
        cells = []
        for ng in NGS:
            for s in SEEDS:
                a, b = rn(SUBJ, ng, s), rn(ref, ng, s)
                if not (ok(a, sfx) and ok(b, sfx)):
                    cells.append(f'  g{ng:<4d}s{s} pending ({a if not ok(a, sfx) else b})')
                    continue
                p = pair(a, b, sfx)
                if p is None:
                    # the subject may publish no such column at all (coarsemix has no main/lat), so
                    # a missing overlap is reported as pending-inapplicable, never read as 0.
                    cells.append(f'  g{ng:<4d}s{s} no shared groups for {COL}')
                    continue
                d, lo, hi, n = p
                vals.append(d)
                tag = 'WIN' if lo > 0 else ('LOSE' if hi < 0 else 'ns')
                cells.append(f'  g{ng:<4d}s{s} {d:+.4f}[{lo:+.4f},{hi:+.4f}] n={n} {tag}')
        print(f'{ref:16s}')
        print('\n'.join(cells))
        if vals:
            excl = sum(1 for v in vals if v > 0) , sum(1 for v in vals if v < 0)
            print(f'  -> quotable {len(vals)} cells: mean>0 in {excl[0]}, mean<0 in {excl[1]}, '
                  f'band {min(vals):+.4f}..{max(vals):+.4f}')
