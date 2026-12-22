#!/usr/bin/env python3
"""Structural census for the Discussion limitations section (CPU only, read-only).

Prints, from the artefacts themselves:
  (1) grid `coarsemix` run directories that own a scored target evaluation and whether any carries a
      source-domain evaluation file (the M1 pilot directory is reported separately, because it does);
  (2) the ckpt-field coverage of source-side evaluation headers, split by naming convention and by
      grid / non-grid, because the endpoint-named side is written by a code path that always stamps
      the field;
  (3) whether the source-pretrain anchor's two convention headers agree class-by-class;
  (4) the number of run directories released.
Usage: python struct_census.py
"""
import glob
import json
import os

RUNS = os.path.join(os.environ.get('D4_ROOT', os.path.dirname(os.path.abspath(__file__))), 'runs')
EVALS = ('eval_test.json', 'eval_test.final.json', 'eval_source.json', 'eval_source.final.json',
         'eval_val.json', 'eval_val.final.json')

# (1) grid coarsemix source-domain coverage
grid, other, pilot = [], [], []
for d in sorted(glob.glob(f'{RUNS}/*coarsemix*')):
    name = os.path.basename(d)
    has_test = [f for f in ('eval_test.json', 'eval_test.final.json') if os.path.exists(f'{d}/{f}')]
    if not has_test:
        continue
    src = [f for f in ('eval_source.json', 'eval_source.final.json') if os.path.exists(f'{d}/{f}')]
    # `m3t_`/`m3r_`/`m3rl*_` are M3 target grids, not pilots: they legitimately have no source leg,
    # and reading them as pilots made the loop below open a file that does not exist (crash after
    # printing (1), so the provenance sections this script exists for never ran).
    bucket = grid if name.startswith('m2_') else other if name.startswith('m3') else pilot
    bucket.append((name, len(has_test), len(src)))
lack = sum(1 for _, _, s in grid if s == 0)
print(f'(1) grid coarsemix directories owning a target-side evaluation: {len(grid)}; '
      f'of these lacking ANY source-side evaluation: {lack}')
for n, t, s in grid:
    print(f'    {n}: test-files={t} src-files={s}')
print(f'(1b) M3-target coarsemix directories owning a target-side evaluation: {len(other)}; '
      f'of these lacking ANY source-side evaluation: {sum(1 for _, _, s in other if s == 0)}')
for n, t, s in other:
    print(f'    {n}: test-files={t} src-files={s}')
for n, t, s in pilot:
    p = f'{RUNS}/{n}/eval_source.json'
    if not os.path.exists(p):
        print(f'    pilot {n}: test-files={t} src-files={s} (no eval_source.json to read)')
        continue
    j = json.load(open(p))
    cols = j.get('src_retention_val_fine_dice', {})
    print(f'    pilot {n}: test-files={t} src-files={s} '
          f'(coarse {cols.get("coarse")} main {cols.get("main")} lat {cols.get("lat")})')

# (2) ckpt-field coverage of source-side headers
buck = {}
for f in sorted(glob.glob(f'{RUNS}/*/eval_source*.json')):
    name = os.path.basename(os.path.dirname(f))
    kind = 'final_name' if f.endswith('.final.json') else 'best_name'
    scope = 'grid' if name.startswith('m2_') else 'm3' if name.startswith('m3') else 'pilot'
    try:
        j = json.load(open(f))
    except (ValueError, OSError) as exc:
        print(f'    UNREADABLE {f}: {exc}')
        continue
    k = (scope, kind)
    b = buck.setdefault(k, [0, 0, []])
    b[0] += 1
    if 'ckpt' not in j:
        b[1] += 1
        b[2].append(name)
print('(2) source-side evaluation headers (files, without a `ckpt` field):')
tot = miss = 0
for k in sorted(buck):
    n, m, who = buck[k]
    tot += n
    miss += m
    print(f'    {k[0]:5s} {k[1]:10s}: {n} files, {m} missing ckpt')
print(f'    ALL: {tot} files, {miss} missing ckpt')
print(f'    grid only: {sum(b[0] for k, b in buck.items() if k[0] == "grid")} files, '
      f'{sum(b[1] for k, b in buck.items() if k[0] == "grid")} missing ckpt')

# (3) anchor convention agreement
for s in (0, 1, 2):
    d = f'{RUNS}/m2_srcpt_pretrain_bna_s{s}'
    a, b = f'{d}/eval_source.json', f'{d}/eval_source.final.json'
    if not (os.path.exists(a) and os.path.exists(b)):
        print(f'(3) anchor s{s}: missing one of the two headers '
              f'(best={os.path.exists(a)} final={os.path.exists(b)})')
        continue
    ja, jb = json.load(open(a)), json.load(open(b))
    ka = ja.get('src_retention_val_fine_dice', {})
    kb = jb.get('src_retention_val_fine_dice', {})
    keys = sorted(set(ka) | set(kb))
    diff = [k for k in keys if ka.get(k) != kb.get(k)]
    print(f'(3) anchor s{s}: {len(keys)} classes compared, {len(diff)} differ {diff}; '
          f'ckpt fields {ja.get("ckpt")!r} / {jb.get("ckpt")!r}; '
          f'coarse {ka.get("coarse")} lateral {ka.get("lat")}')

# (4) released directories
allruns = sorted(os.listdir(RUNS))
with_eval = [r for r in allruns if any(os.path.exists(f'{RUNS}/{r}/{e}') for e in EVALS)]
m2 = [r for r in with_eval if r.startswith('m2_')]
print(f'(4) runs/ directories: {len(allruns)} total, {len(with_eval)} owning at least one '
      f'evaluation file ({len(m2)} of them m2_*), {len(allruns) - len(with_eval)} with none')
