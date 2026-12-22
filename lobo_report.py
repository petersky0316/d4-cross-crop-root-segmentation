"""LOBO fold reporter (rapeseed leave-one-batch-out), CPU-only, receipt-gated.

Why this file exists: `gate.py` refuses a contrast whose two runs share fewer than 3 groups,
and every fold's test split is exactly ONE batch, so the fold wave can never produce a cluster
bootstrap CI. Leaving folds to `gate.py` prints pending, which reads as "not run" instead of
"not estimable". Here the reading unit is the image: a fold gives a point estimate, the
per-image dispersion around it, and a per-image paired sign count; the 4 folds are then the
independent units for an ordinal count. No CI, no star, no significance word anywhere.

Reuse, not reinvention: `gate.quotable` / `gate.REC` / `gate.REC_BY_LOG` are the same admission
test the main tables use, so a fold cell cannot appear here before its `DONE` receipt lands.

    CKPT=final NG=2 python lobo_report.py
"""
import os
import json
import statistics as st

import gate  # module-level: parses the ledgers, fills REC / SFX / quotable


RUNS = gate.RUNS
SFX = gate.SFX
CKPT = gate.CKPT
NG = gate.GROUPS[0] if gate.GROUPS else 2
FOLDS = os.environ.get('FOLDS', 'A,B,C,D').split(',')
ARMS = os.environ.get('LOBO_ARMS', 'coarsemix hiermix').split()
# 'a:b' means "per-image paired diffs of a minus b, over stems both arms scored".  Every pair the
# prose can quote is printed by default: `numaudit.py` builds its allowed pool from this output, so
# a pair omitted here would leave its quoted digits either unmatched or matched by accident.
PAIRS = [tuple(p.split(':')) for p in os.environ.get(
    'PAIRS', 'coarsemix:zeroshot hiermix:coarsemix hiermix:zeroshot').split()]
METRICS = ['coarse', 'main', 'lat']


def imgs(rn):
    """{stem: record} for a receipted run, or None if pending / unquotable / a best-copy."""
    p = f'{RUNS}/{rn}/eval_test{SFX}_per_img.json'
    if not os.path.exists(p) or not gate.quotable(rn, SFX, 'test'):
        return None
    if SFX:  # an endpoint-named file whose header is not an endpoint read is a copy of best.pt
        h = f'{RUNS}/{rn}/eval_test{SFX}.json'
        if not os.path.exists(h) or json.load(open(h)).get('ckpt') != 'final':
            return None
    return {r['stem']: r for r in json.load(open(p))}


def vals(d, metric):
    """only images where this run scored the head (None = the arm owns no such head)."""
    return {k: v[metric] for k, v in d.items() if v.get(metric) is not None}


def name(f, arm):
    return (f'm3rl{f}_zeroshot_s0' if arm == 'zeroshot' else f'm3rl{f}_{arm}_g{NG}_s0')


def cell(d):
    out = []
    for m in METRICS:
        v = vals(d, m)
        if not v:
            out.append(f'{m:6s}   n/a (no head)')
            continue
        mean = st.mean(v.values())
        sd = st.stdev(v.values()) if len(v) > 1 else 0.0
        out.append(f'{m:6s} {mean:.4f} +-sd{sd:.3f} n={len(v)}')
    return '  '.join(out) + f'  [groups={len({r["group"] for r in d.values()})} imgs={len(d)}]'


def paired(da, db, label):
    """per-image a-b for every metric both arms score; never a CI at n_groups=1."""
    lines = []
    for m in METRICS:
        va, vb = vals(da, m), vals(db, m)
        ks = sorted(set(va) & set(vb))
        if not ks:
            lines.append(f'      {m:6s} not estimable — '
                         + ('one arm scores no such head (structural, not pending)'
                            if not va or not vb else 'no shared image'))
            continue
        d = [va[k] - vb[k] for k in ks]
        pos = sum(1 for x in d if x > 0)
        neg = sum(1 for x in d if x < 0)
        lines.append(f'      {m:6s} mean {st.mean(d):+.4f} median {st.median(d):+.4f} '
                     f'imgs +{pos}/-{neg}/={len(d) - pos - neg} of n={len(ks)} '
                     f'(1 batch: direction only, no CI)')
    return [f'   {label}'] + lines


def main():
    print(f'== rapeseed LOBO folds [{CKPT}] — each fold tests ONE batch, so every number is a '
          f'point estimate over images; at n_groups=1 no bootstrap CI exists by construction')
    print('   ledgers admitted: ' + ', '.join(
        f'{k}[DONE={v["done"]} admitted@{CKPT}={v["admitted"]}]'
        for k, v in sorted(gate.REC_BY_LOG.items())))
    print(f'   arm naming: m3rl<f>_{ARMS[0]}_g{NG}_s0 ... + m3rl<f>_zeroshot_s0 (frozen source '
          f'weights re-scored on that fold = the fold anchor)')

    n_cell = n_ok = 0
    pending = []
    got = {}
    for f in FOLDS:
        print(f'\n-- fold {f}')
        got[f] = {}
        for a in ARMS + ['zeroshot']:
            rn = name(f, a)
            if a == 'zeroshot':
                d = imgs(rn)
                if d is None:
                    pending.append(f'{rn} (fold anchor, no receipt)')
                else:
                    got[f]['zeroshot'] = d
                    print(f'   {a:14s} {cell(d)}')
                continue
            n_cell += 1
            d = imgs(rn)
            if d is None:
                pending.append(f'{rn}')
                print(f'   {a:14s} pending (no receipted eval_test{SFX or ".best"}_per_img.json)')
                continue
            n_ok += 1
            got[f][a] = d
            print(f'   {a:14s} {cell(d)}')
        for pa, pb in PAIRS:
            if pa in got[f] and pb in got[f]:
                print('\n'.join(paired(got[f][pa], got[f][pb], f'{pa} - {pb}, per image')))

    print('\n== cross-fold summary (the folds themselves are the independent units)')
    for x, y in PAIRS:
        per = {m: {} for m in METRICS}
        for f in FOLDS:
            if x not in got.get(f, {}) or y not in got.get(f, {}):
                continue
            for m in METRICS:
                va, vb = vals(got[f][x], m), vals(got[f][y], m)
                ks = sorted(set(va) & set(vb))
                if ks:
                    per[m][f] = st.mean([va[k] - vb[k] for k in ks])
        for m, v in per.items():
            if not v:
                empty = sorted({arm for f in FOLDS for arm in (x, y) if arm in got.get(f, {})
                                and not vals(got[f][arm], m)})
                reason = (f'{" + ".join(empty)} scores no {m} head (structural, not pending)'
                          if empty else 'no fold pair scored yet')
                print(f'   {x} - {y} {m:6s}: not estimable — {reason}')
                continue
            favor = sum(1 for z in v.values() if z > 0)
            print(f'   {x} - {y} {m:6s}: {favor}/{len(v)} folds favour {x}, '
                  f'mean-of-folds {st.mean(v.values()):+.4f} '
                  + '(' + ', '.join(f'{k}:{z:+.4f}' for k, z in sorted(v.items())) + ') '
                  f'— n={len(v)} independent batches, an ordinal count, not a test')

    print(f'\n== coverage: {n_ok}/{n_cell} fold arm cells receipted'
          + ('; PENDING (do not quote): ' + ', '.join(pending) if pending else '; none pending'))
    if gate.NOREC:
        print('   !! artifacts present without a DONE receipt: ' + '; '.join(sorted(gate.NOREC)))
    if not n_ok:
        print('   nothing receipted yet: this run is the "grid not started" case and prints no '
              'summary numbers by design — a check that goes silent cannot be told from one that '
              'never ran')


if __name__ == '__main__':
    main()
