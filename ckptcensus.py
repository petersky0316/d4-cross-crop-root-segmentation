"""Boundary-vs-mid identity test over every run that owns both checkpoint legs.

Claim under test (registered in the notebook at 01:24 / 02:16): a run whose validation-selected
checkpoint IS the last epoch reads identical metrics under both conventions, because the two arms
load the same weights; a run selected mid-training must differ. Equality is therefore an identity
for boundary rows and a discriminator for mid rows -- and it tells us whether the endpoint leg adds
any information at all.

Selection rule read from train.py:452 (`if sc > best` -- strict), so best epoch = FIRST epoch that
attains the maximum selection score. Score column: val_coarse for coarsemix/srcpt_pretrain, else
val_lat. Costs CPU only; loads no checkpoints, starts no jobs.
"""
import glob
import json
import os
import re

D = os.environ.get('D4_ROOT', os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(D, 'logs', 'm2.log')
COARSE_SELECTED = ('coarsemix', 'srcpt_pretrain')


def receipts():
    r = set()
    for line in open(LOG, encoding='utf-8'):
        m = re.search(r'\] DONE (\S+)', line)
        if m:
            r.add(m.group(1))
    return r


def score_col(arm):
    return 'val_coarse' if arm in COARSE_SELECTED else 'val_lat'


def best_from_log(run):
    """(best_ep, last_ep, best_score, n_val_lines) or None when the log is unusable."""
    p = os.path.join(D, 'runs', run, 'log.jsonl')
    if not os.path.exists(p):
        return None
    arm = None
    cfg = os.path.join(D, 'runs', run, 'config.json')
    if os.path.exists(cfg):
        arm = json.load(open(cfg)).get('arm')
    rows = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get(score_col(arm)) is not None]
    if not rows:
        return None
    col = score_col(arm)
    mx = max(r[col] for r in rows)
    bep = next(r['ep'] for r in rows if r[col] == mx)
    return bep, rows[-1]['ep'], mx, len(rows)


def flat(obj, pre=''):
    """Flatten to leaf numbers so equality means every published field, not three columns."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ('run', 'ckpt'):
                continue
            out.update(flat(v, f'{pre}.{k}'))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flat(v, f'{pre}[{i}]'))
    else:
        out[pre] = obj
    return out


def cmp_pair(run):
    base = os.path.join(D, 'runs', run)
    a = json.load(open(os.path.join(base, 'eval_test.json')))
    b = json.load(open(os.path.join(base, 'eval_test.final.json')))
    fa, fb = flat(a), flat(b)
    keys = sorted(set(fa) | set(fb))
    diffs = [(k, fa.get(k), fb.get(k)) for k in keys if fa.get(k) != fb.get(k)]
    n = len(keys)
    worst = max((abs(x - y) for _, x, y in diffs if isinstance(x, (int, float))
                 and isinstance(y, (int, float))), default=0.0)
    return n, len(diffs), worst, diffs[:3]


def src_pair(run):
    a = json.load(open(os.path.join(D, 'runs', run, 'eval_source.json')))
    b = json.load(open(os.path.join(D, 'runs', run, 'eval_source.final.json')))
    ra = a['src_retention_val_fine_dice']
    rb = b['src_retention_val_fine_dice']
    assert set(ra) == set(rb) == {'main', 'lat', 'seed', 'hypo', 'leaf', 'petiole', 'coarse', 'any_org'}, \
        f'{run}: class-set drift {set(ra)} / {set(rb)}'
    diffs = {k: (ra[k], rb[k]) for k in ra if ra[k] != rb[k]}
    return len(ra), len(diffs), diffs


def main():
    rec = receipts()
    print(f'DONE receipts in log: {len(rec)}')
    rows, problems, pending = [], [], []
    for d in sorted(glob.glob(os.path.join(D, 'runs', 'm2_*'))):
        run = os.path.basename(d)
        if not (os.path.exists(f'{d}/eval_test.json') and os.path.exists(f'{d}/eval_test.final.json')):
            continue
        tag = f'ckptfinal_{run}'
        if tag not in rec:
            pending.append(run)
            continue
        bl = best_from_log(run)
        n, nd, worst, samp = cmp_pair(run)
        cls = 'unknown' if bl is None else ('boundary' if bl[0] == bl[1] else 'mid')
        s = (None, None, None)
        if os.path.exists(f'{d}/eval_source.final.json') and f'srcfinal_{run}' in rec:
            s = src_pair(run)
        rows.append((run, cls, bl, n, nd, worst, s))
        expect_equal = (cls == 'boundary')
        got_equal = (nd == 0)
        if expect_equal != got_equal:
            problems.append((run, cls, nd, worst, samp))

    print(f'\n{"run":<30} {"class":<9} {"best_ep/last":<13} {"fields":<7} {"diff":<5} {"maxΔ":<8} src:diffs')
    for run, cls, bl, n, nd, worst, s in rows:
        be = f'{bl[0]}/{bl[1]}' if bl else '?'
        sd = f'{s[1]}/{s[0]}' if s[0] else '-'
        print(f'{run:<30} {cls:<9} {be:<13} {n:<7} {nd:<5} {worst:<8.4f} {sd}')

    nb = sum(1 for r in rows if r[1] == 'boundary')
    nm = sum(1 for r in rows if r[1] == 'mid')
    eq = sum(1 for r in rows if r[4] == 0)
    print(f'\npairs tested: {len(rows)} ({nb} boundary, {nm} mid, '
          f'{sum(1 for r in rows if r[1] == "unknown")} unknown)   bit-identical: {eq}')
    print(f'identity holds (equal iff boundary): {not problems}')
    for run, cls, nd, worst, samp in problems:
        print(f'  MISMATCH {run} class={cls} ndiff={nd} maxΔ={worst:.4f}')
        for k, a, b in samp:
            print(f'      {k}: best={a} final={b}')
    if pending:
        print(f'artifacts present but sidecar NOT receipted (never quoted): {len(pending)} -> '
              + ' '.join(pending))


if __name__ == '__main__':
    main()
