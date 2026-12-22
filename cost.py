"""Measured compute cost, derived from the orchestrator logs — never from promises.

logs/m2.log (and m3.log) carry wall-clock stamps written by the launcher itself:
  [MM-DD_HH:MM] START <run> gpu<k> / TRAIN_END <run> rc=N / DONE <run>
so train_min and eval_min per job are read, not modelled. The pending queue is then
priced with the median of the jobs already finished, which is why the projection moves
with real box contention instead of a stale planning number.
"""
import os
import re
import sys
import datetime as dt

D4 = os.environ.get('D4_ROOT', os.path.dirname(os.path.abspath(__file__)))
STAMP = re.compile(r'\[(\d{2})-(\d{2})_(\d{2}):(\d{2})\]\s+(\w+)\s+(\S+)')


def parse(log):
    ev = []
    for ln in open(f'{D4}/logs/{log}'):
        m = STAMP.search(ln)
        if m:
            mo, d, h, mi, kind, rn = m.groups()
            ev.append((dt.datetime(2026, int(mo), int(d), int(h), int(mi)), kind, rn, ln.strip()))
    out, cur = {}, {}
    for t, kind, rn, ln in ev:
        if kind == 'START':
            cur[rn] = {'t_start': t, 'gpu': (re.search(r'gpu(\d)', ln) or [None, '?'])[1]}
        elif kind == 'TRAIN_END' and rn in cur:
            cur[rn]['t_train'] = t
        elif kind == 'DONE' and rn in cur:
            cur[rn]['t_done'] = t
            out[rn] = cur.pop(rn)
    for rn, v in cur.items():                      # still running
        out[rn] = v
    return out


def mins(a, b):
    return None if not a or not b else round((b - a).total_seconds() / 60, 1)


ARMS = ['srcpt_pretrain', 'srcpt_finetune', 'zero_shot', 'fullref200', 'fullref', 'coarsemix',
        'abNoReplay', 'abNohier', 'abNos', 'hiermix44', 'hiermixD', 'hiermix200', 'hiermix',
        'genpt', 'scratch']
# Every train median in a ledger is a median of that grid's epoch count (`EP=${EP:-100}` in m2.sh
# and m3.sh), so a queue row that overrides the epoch count inline cannot be read off the arm
# median: `m2_hiermix200_g15_s0 --epochs 200` costed at hiermix's 100-epoch median came out half
# the job. GRID_EP is the denominator of that ratio and is an env because a wave's own grid length
# is a property of the wave, not of the row.
GRID_EP = int(os.environ.get('GRID_EP', '100'))
EPOCH_RE = re.compile(r'--epochs\s+(\d+)')


def arm_of(rn):
    """Sub-arm, read from the run name. NOT config.json's `arm`: every hiermix ablation
    is trained with --arm hiermix, so grouping by that field folds a 2.7 h job (4+4 patches)
    together with a 4.4 h one (8+8) and prices the whole queue from the wrong median.
    Order matters: the more specific names must precede 'hiermix'."""
    for a in ARMS:
        if a in rn:
            return a
    return rn.split('_')[1]


def arm_of_legacy(rn):
    """Pre-2026-11-26 grouping, kept so published cost lines stay reproducible."""
    a = arm_of(rn)
    return 'hiermix' if a in ('hiermix44', 'hiermixD') else a


def budget_of(rn):
    m = re.search(r'_(?:g|b)([\d.]+)_s', rn)
    return m.group(1) if m else '-'


def _mt(p):
    return dt.datetime.fromtimestamp(os.path.getmtime(p)) if os.path.exists(p) else None


def part_medians(ev):
    """Per-part eval cost, read off artefact mtimes inside receipted runs:
    final.pt -> eval_test.json -> eval_val.json -> eval_source.json.
    Needed because an eval-only queue row (a --ckpt final sidecar) emits no START line,
    so it has no log gap to price and no START/DONE pair to be found by the train-run
    regex — counting only train_run rows under-reported the pending queue by ~7 GPU·h."""
    seq = {'test': ('final.pt', 'eval_test.json'),
           'val': ('eval_test.json', 'eval_val.json'),
           'src': ('eval_val.json', 'eval_source.json')}
    out = {}
    for k, (a, b) in seq.items():
        gaps = []
        for rn in ev:
            d = f'{D4}/runs/{rn}'
            ta, tb = _mt(f'{d}/{a}'), _mt(f'{d}/{b}')
            g = mins(ta, tb)
            if g is not None and g > 0:
                gaps.append(g)
        if gaps:
            gaps.sort()
            out[k] = gaps[len(gaps) // 2]
    return out


def main(log='m2.log', queue=None, cards=4):
    ev = parse(log)
    rows = []
    for rn, v in sorted(ev.items()):
        rows.append((rn, arm_of(rn), budget_of(rn), mins(v['t_start'], v.get('t_train')),
                     mins(v.get('t_train'), v.get('t_done')), v.get('gpu')))
    done = [r for r in rows if r[4] is not None]
    print(f'== {log}: {len(rows)} jobs touched, {len(done)} fully finished')
    print(f'{"run":34s}{"arm":18s}{"grp":>6s}{"train":>8s}{"eval":>7s}{"gpu":>4s}')
    for r in rows:
        print(f'{r[0]:34s}{r[1]:18s}{r[2]:>6s}'
              f'{("-" if r[3] is None else r[3]):>8}{("-" if r[4] is None else r[4]):>7}{r[5]:>4s}')
    med = {}
    for a in sorted({r[1] for r in done}):
        tr = sorted(r[3] for r in done if r[1] == a)
        ea = sorted(r[4] for r in done if r[1] == a)
        med[a] = (tr[len(tr) // 2], ea[len(ea) // 2])
        print(f'median {a:18s} train={tr[len(tr)//2]:.0f}min eval={ea[len(ea)//2]:.0f}min (n={len(tr)})')
    if queue and os.path.exists(queue):
        pend = [l for l in open(queue) if l.strip()]
        # A '#' row is a parked/disabled entry: it must be excluded from pricing and printed, never
        # silently dropped by the train_run regex (that made the job count disagree with the hours).
        parked = [l for l in pend if l.lstrip().startswith('#')]
        pend = [l for l in pend if not l.lstrip().startswith('#')]
        if parked:
            print('PARKED (excluded from pricing): %d row(s) -> %s'
                  % (len(parked), [p.strip()[:60] for p in parked]))
        est = 0.0
        est_legacy = 0.0
        miss = []
        unpriced = []
        scaled = []
        like = []
        # An arm absent from this ledger is not absent from the experiment, and the hiermix rule is
        # the wrong model for the target-only arms: `fullref` carries no source replay and no
        # hierarchy heads, and it measured 107 min against `hiermix`'s 254 on wheat and 88 against
        # 234 on tomato -- i.e. it runs at the `scratch` pace, because the per-step cost is the
        # replayed patches and the extra heads, not the labelled-group count. LIKE names that class
        # witness; unset, every ledger's printed price stays byte-identical to the booking figure.
        _like = os.environ.get('LIKE')
        if _like and _like not in med:
            print(f'  LIKE={_like} is not measured on {log}; the hiermix rule stays in force')
            _like = None
        for l in pend:
            m = re.search(r'train_run (\S+)', l)
            if not m:
                continue
            rn = m.group(1)
            a = arm_of(rn)
            tot_hier = sum(med['hiermix']) if 'hiermix' in med else None
            eps = [int(x) for x in EPOCH_RE.findall(l)]
            twin = re.sub(r'\d+$', '', a)
            if a in med:
                # its own measured median already carries the epochs those runs were trained for
                est += sum(med[a])
            elif eps and twin in med:
                # no measured twin for this sub-arm, but its 100-epoch parent is on the ledger:
                # scale the train leg by the row's own epoch count and keep the eval leg as measured
                f = eps[-1] / GRID_EP
                est += med[twin][0] * f + med[twin][1]
                scaled.append(f'{rn} @{eps[-1]}ep -> {twin} x{f:g} '
                              f'({med[twin][0]:.0f}->{med[twin][0] * f:.0f}min train)')
            elif _like is not None:               # operator named the class this arm belongs to
                est += sum(med[_like])
                like.append(rn)
            elif tot_hier is not None:            # no finished twin yet: price like the mixed arm
                est += tot_hier
                miss.append(rn)
            else:                                 # nothing measured -> no invented number
                unpriced.append(rn)
            leg = arm_of_legacy(rn)
            est_legacy += (sum(med[leg]) if leg in med
                           else tot_hier if tot_hier is not None else 0.0)
        print(f'\npending {len(pend)} jobs -> {est/60:.1f} GPU·h '
              f'(sub-arm medians; {len(miss)} priced like hiermix: {miss})'
              + (f'\n  epoch-scaled from a parent-arm median: {len(scaled)} -> '
                 + '; '.join(scaled) if scaled else '')
              + (f'\n  priced like LIKE={_like} at {sum(med[_like]):.0f}min: {len(like)} -> '
                 + '; '.join(like) if like else '')
              + (f'\n  UNPRICED (no measured twin at all): {len(unpriced)} -> {unpriced}'
                 if unpriced else ''))
        print(f'  legacy-folded estimate (hiermix44/D counted as hiermix): {est_legacy/60:.1f} GPU·h')
        for pen in (1.0, 1.35, 1.5):
            print(f'  wall clock at {cards} cards x{pen}: {est/60/cards*pen:.1f} h'
                  + ('  [no co-tenant]' if pen == 1.0 else ''))
        # eval-only rows (no train_run): priced from measured artefact gaps, not assumed
        pm = part_medians(ev)
        cnt, est_ev, unp = {}, 0.0, []
        for l in pend:
            if 'train_run' in l:
                continue
            m = re.match(r'ev_run (\S+)(?:\s+(\S+))?', l.strip())
            if m:
                # One m3.sh ev_run row is a whole eval sequence (test, val, and src only for arms
                # that own a source head) and its text carries no --arm token, so the classifier
                # below would file it as unpriced and print a 0.0 pending total for a live queue.
                passes = ['test', 'val'] + (['src'] if m.group(2) == 'src' else [])
                if any(p not in pm for p in passes):
                    unp.append(l.strip()[:48])
                    continue
                for p in passes:
                    cnt[p] = cnt.get(p, 0) + 1
                    est_ev += pm[p]
                continue
            if '--arm eval_src' in l:
                k = 'src'
            elif '--arm eval' in l:
                k = 'val' if '--part val' in l else 'test'
            else:
                unp.append(l.strip()[:48])
                continue
            if k not in pm:
                unp.append(l.strip()[:48])
                continue
            cnt[k] = cnt.get(k, 0) + 1
            est_ev += pm[k]
        print(f'  eval-only rows, NOT counted above: {sum(cnt.values())} -> {est_ev/60:.1f} GPU·h '
              f'({", ".join(f"{v}x {k}-pass @{pm[k]:.1f}min" for k, v in sorted(cnt.items()))})'
              + (f'  [unpriced: {unp}]' if unp else ''))
        tot = est + est_ev
        print(f'  pending TOTAL incl. eval-only: {tot/60:.1f} GPU·h')
        for pen in (1.0, 1.35, 1.5):
            print(f'  wall clock (total) at {cards} cards x{pen}: {tot/60/cards*pen:.1f} h')


if __name__ == '__main__':
    log = sys.argv[1] if len(sys.argv) > 1 else 'm2.log'
    base = os.path.basename(log)
    if os.environ.get('QUEUE'):
        # Price a queue the ledger named by argv does not own, e.g. a target wave that has not
        # produced its first median yet: the medians stay measured (m2.log), only the pending
        # side is redirected. Without this the only pre-launch figure is a hand-built one.
        q = os.environ['QUEUE']
    elif base == 'm2.log':
        q = '/tmp/d4_m2_queue'
    elif base.startswith('m3_'):
        # m3.sh keeps one queue per target: logs/m3_<name>.log <-> /tmp/d4_m3_<name>
        q = f'/tmp/d4_m3_{base[3:-4]}'
    else:
        q = None
    main(log, q, int(sys.argv[2]) if len(sys.argv) > 2 else 4)
