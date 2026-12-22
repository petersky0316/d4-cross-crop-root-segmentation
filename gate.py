#!/usr/bin/env python
"""M2 gate: evaluate the pre-registered criteria in "M2 预注册修订" item 4.

Primary metric = lateral-root Dice on the leak-free wheat test split (191 groups).
Gate passes only if hiermix beats BOTH opponents of the amended criterion (notebook line 294:
srcpt_finetune and scratch — coarsemix was dropped because it has no lateral head by
construction) at >=2 budget points, where "beats" means the group-bootstrap 95% CI excludes 0
in >=2 of the 3 seeds, AND source retention holds (coarse >= 95% of the source-pretrain anchor,
main/lateral drop <= 0.02). Anything else is written up as a negative result.

Usage: gate.py [--part test]         # wheat M2 grid (m2_, groups 15/40/80/125)
       PFX=m3t_ NG=4,8,16 gate.py    # a target's own grid (e.g. tomato M3)
"""
import json
import os
import re
import sys
import glob

import numpy as np

D4 = os.environ.get('D4_ROOT', os.path.dirname(os.path.abspath(__file__)))
RUNS = f'{D4}/runs'
SEEDS = [int(x) for x in os.environ.get('SEEDS', '0 1 2').split()]
# A one-seed case study (rapeseed LOBO folds) cannot satisfy "2 of 3 seeds"; the threshold
# follows the seeds actually scheduled, and the printout says so.
NEED = min(2, len(SEEDS))
PFX = os.environ.get('PFX', 'm2_')
# The budget axis belongs to the wave, so it defaults from PFX rather than from wheat's grid: an
# m3 call that forgot NG= would otherwise score `m3t_*_g15_s*` names that never existed and print an
# empty verdict as if it were a finding (paper_table.py's budget_audit covers the same trap there).
GROUPS = [int(x) for x in os.environ.get(
    'NG', {'m3t_': '4,8,16', 'm3r_': '3'}.get(PFX, '15,40,80,125')).split(',')]
# The label lands in every printed verdict line, and those lines are quoted verbatim into the
# manuscript's provenance notes — a wheat default on an m3 run would mislabel the target it scores.
LABEL = os.environ.get('LABEL') or (
    'wheat M2 grid' if PFX == 'm2_'
    else f'{PFX.rstrip("_")} grid, budgets {GROUPS}, seeds {SEEDS}')
CORE = ['scratch', 'genpt', 'srcpt_finetune', 'coarsemix', 'hiermix']
# 6.5 item 5 removed the random-head main/lat columns, so coarsemix is undefined on laterals
# by construction; the lateral gate runs against the two arms that do own a fine head.
VS = os.environ.get('VS', 'srcpt_finetune,scratch').split(',')
# 'final' reads the sidecar artifacts written by train.py --ckpt final, so the checkpoint-
# selection effect stays measurable without touching the published best.pt numbers.
CKPT = os.environ.get('CKPT', 'best')
if CKPT not in ('best', 'final'):
    # An unchecked value silently becomes a bogus suffix (CKPT='' -> 'eval_test._per_img.json'),
    # which reads as "artifact missing" and drops table cells instead of failing.
    raise SystemExit(f'CKPT must be best|final, got {CKPT!r}')
SFX = '' if CKPT == 'best' else '.' + CKPT
ABL = ['abNoReplay', 'abNohier', 'abNos', 'hiermix44', 'hiermixD']
# The 200-epoch twin controls fill the budget cells they were trained at (hiermix200 = wheat g15 and
# g40), so they cannot be swept over `GROUPS + [None]` like a grid arm: that invented names such as
# `m2_hiermix200_g0_s1` and reported them as a budget the target chose not to schedule.  A tier
# listed here but not yet receipted prints as `not run yet`, never as a published cell.
SINGLE_BUDGET = {'m2_': {'hiermix200': (15, 40)}, 'm3t_': {}, 'm3r_': {}}.get(PFX, {})
NB = 5000
MIN_CLUSTERS = int(os.environ.get('MINCL', '25'))
# A bootstrap CI resamples the *independent* units, so its width is not comparable across pools:
# wheat has 191 test groups, tomato 8 plants, rapeseed 9 batches. Thin-pool tags get starred and
# the pool size is printed — the pre-registered counting rule is untouched, but an 8-unit
# interval can no longer be read out of a table as significance.


def run(arm, ng, s):
    if arm in ('fullref', 'fullref200'):
        # budget-free reference arms: one run per seed, named by the label fraction, not by ng
        return f'{PFX}{arm}_b1.0_s{s}'
    if arm == 'pretrain':
        # M3 targets re-score the same source weights on their own test split
        return f'{PFX}zeroshot_s{s}' if PFX != 'm2_' else f'm2_srcpt_pretrain_bna_s{s}'
    return f'{PFX}{arm}_g{ng}_s{s}'


COPY_ART = set()
NOREC = set()
SRC_COPY = []   # retention cells whose endpoint admissibility rests on a copy / a boundary proof


REC = set()


def _is_ledger(path):
    """Admit a receipt file by what it contains, not by how it is named.

    m3.sh writes its per-target ledger as logs/m3_<target>.log and each run's console output as
    logs/m3_<run>.log, and both match `m3_*.log`; worker spawns add logs/m3_<target>_worker0.log.
    A name glob therefore scans console output for receipts (none there today, so the defect is
    latent), and the next target's leftover zero-byte or stale files would join the ledger.
    Only the orchestrator's own job bookkeeping — train_run's TRAIN_END, zero_shot's ZEROSHOT —
    appears in a wave ledger, so that is the admission test.
    """
    try:
        with open(path) as fh:
            return any(re.search(r'\]\s+(?:TRAIN_END|ZEROSHOT)\s', ln) for ln in fh)
    except OSError:
        return False


# One ledger per wave: m2.log owns the wheat grid, m3.sh keeps logs/m3_<target>.log per target.
# Reading only m2.log left every m3_ run permanently `quotable by exemption` (see quotable), i.e.
# external-validation cells would have been published with no receipt behind them at all.
LOGS = [f'{D4}/logs/m2.log'] + sorted(
    g for g in glob.glob(f'{D4}/logs/m3_*.log') if _is_ledger(g))
# REC is the union over every admitted ledger, so quoting len(REC) as "the receipts in
# logs/<one>.log" attributes other waves' rows to it (it did: 238 printed against m2.log's 187
# once the tomato wave landed). This census keeps the per-file counts, because the provenance line
# of a target's table must be checkable against `grep -c` on that one file.
REC_BY_LOG = {}
# m2 names the leg in the tag (`srcfinal_m2_x`); m3.sh names one run per DONE line and lists the
# files that receipt it (`... ckpt=final artefacts: eval_test.final.json eval_source.final.json`).
# Without reading that list, every m3 retention cell is an unreceipted re-score forever.
ART = {}
for _lg in LOGS:
    _st = REC_BY_LOG.setdefault(os.path.basename(_lg), dict(done=0, admitted=0, ckptfinal=0,
                                                            srcfinal=0, inline_best=0,
                                                            inline_final=0))
    for _l in open(_lg):
        _m = re.match(r'\[\S+\]\s+DONE\s+(\S+)(?:\s+ckpt=(\w+))?', _l.strip())
        if _m:
            _st['done'] += 1
            for _p in ('ckptfinal_', 'srcfinal_'):
                if _m.group(1).startswith(_p):
                    _st[_p[:-1]] += 1
            # The two dialects are disjoint (m2.log carries no `ckpt=` field at all), so the inline
            # counts are the only way an m3 ledger's endpoint receipts reach a provenance line:
            # printing just the tag census called a fully re-scored tomato wave "ckptfinal 0".
            if _m.group(2) in ('best', 'final'):
                _st['inline_' + _m.group(2)] += 1
            # m2 encodes the leg in the tag name (`ckptfinal_x`), so a tag with no `ckpt=` field
            # is admitted under whichever convention is running. m3.sh writes `DONE <run>
            # ckpt=<c>`, and there one leg must never admit the other: a final-leg receipt is only
            # a receipt for the final-convention cell.
            if _m.group(2) is None or _m.group(2) == CKPT:
                _st['admitted'] += 1
                REC.add(_m.group(1))
                _a = _l.split('artefacts:', 1)
                if len(_a) == 2:
                    ART.setdefault(_m.group(1), set()).update(_a[1].split())


def quotable(rn, sfx, part='test'):
    """A file existing is not a receipt: ev_run writes the per-image artifact before its DONE
    line, so a mid-population matrix can look complete. Every wave now has a ledger: an `m2_` run
    is admitted by m2.log, an `m3*` run by the target log that names it, and an unknown prefix by
    nothing (a new wave must add its log to LOGS above rather than fall through as quotable).
    Each endpoint leg carries its OWN receipt tag (the test re-score is `ckptfinal_`, the source
    re-score is `srcfinal_`), and one leg never proves the other — an earlier version asked
    `{ckptfinal_, srcfinal_} & REC`, so a srcfinal landing first made the test cell quotable."""
    if rn.startswith('m2_'):
        if not sfx:
            return rn in REC
        return ('srcfinal_' if part == 'src' else 'ckptfinal_') + rn in REC
    if rn.startswith(('m3t_', 'm3r')):
        # `m3r` is deliberately unpunctuated: the LOBO folds are generated as `m3rl<letter>_g*_s*`,
        # so a trailing underscore would leave every fold cell unquotable and the wave would read
        # as uniformly pending instead of as missing receipts.
        # No tag test needed: m3.sh stamps `DONE <run> ckpt=<c>`, and the ledger reader above only
        # admits a row whose ckpt matches the convention being scored, so `rn in REC` is already
        # convention-scoped — an m3 best-leg receipt cannot admit this run's endpoint cell.
        return rn in REC
    return False


def _last_ep(rn):
    """Last epoch written in the run's own log.jsonl (= the epoch final.pt holds)."""
    p = f'{RUNS}/{rn}/log.jsonl'
    if not os.path.exists(p):
        return None
    eps = [j['ep'] for j in map(json.loads, open(p)) if j.get('ep') is not None]
    return eps[-1] if eps else None


def _best_ep(rn):
    """Stored selection epoch of best.pt. Loaded lazily so the pre-registered 'best' convention
    output stays byte-identical and torch-free; only endpoint-convention cells need it."""
    p = f'{RUNS}/{rn}/best.pt'
    if not os.path.exists(p):
        return None
    try:
        import torch
    except Exception:
        return None
    try:
        return torch.load(p, map_location='cpu', weights_only=False).get('ep')
    except Exception:
        return None


def _boundary(rn):
    """True when best.pt holds the last epoch, i.e. the two conventions read the same weights.
    Returns None (not False) when either epoch is unreadable, so a torch-free import can never
    report 'no boundary rows' as a finding."""
    e, l = _best_ep(rn), _last_ep(rn)
    return None if (e is None or l is None) else e == l


def census_names():
    """Every run name this grid can legitimately occupy.

    A `GROUPS + [None]` sweep over every arm is not legitimate here: the None slot has always been
    the budget-free naming, so it re-emitted the fullref directory once per arm and, for an arm
    whose name does carry a budget, invented cells that no wave ever trains. Each arm class gets
    the slots it actually has.
    """
    for a in CORE + ABL:
        for g in GROUPS:
            for s in SEEDS:
                yield run(a, g, s)
    for a in ('fullref', 'fullref200'):        # budget-free: named by label fraction, not by g
        for s in SEEDS:
            yield run(a, 0, s)
    for a, ngs in sorted(SINGLE_BUDGET.items()):   # 200-epoch twins: exactly one grid cell
        for g in ngs:
            for s in SEEDS:
                yield run(a, g, s)
    for s in SEEDS:                             # run('pretrain', ...) ignores its budget
        yield run('pretrain', 0, s)


def boundary_census():
    """{run name: 'boundary'|'mid'|'unres'|'absent'} over the arms this wave can name.

    Keyed by run name rather than by (arm, budget, seed) slot: a budget-free arm resolves to one
    directory that is visited once per budget section, and the un-deduped tally printed 3 zeroshot
    anchors as "9 existing run(s)".  'unres' means the directory exists but its epochs cannot be
    read, which is never silently folded into 'mid'.
    """
    cls = {}
    for rn in census_names():
        if not os.path.exists(f'{RUNS}/{rn}'):
            cls.setdefault(rn, 'absent')
            continue
        b = _boundary(rn)
        # an existing directory whose epoch cannot be read outranks a boundary verdict, so a
        # torch-less import cannot report the census as if it had read the headers
        if cls.get(rn) != 'unres':
            cls[rn] = 'unres' if b is None else ('boundary' if b else 'mid')
    return cls


def print_boundary_census():
    """Cross-convention agreement is only evidence on rows where the two checkpoints differ, and a
    table reader cannot see the epoch -- so the row set is printed instead of left to a hand count."""
    cls = boundary_census()
    n = {k: sum(1 for v in cls.values() if v == k) for k in ('boundary', 'mid', 'unres', 'absent')}
    bd = sorted(k for k, v in cls.items() if v == 'boundary')
    exist = n['boundary'] + n['mid'] + n['unres']
    print(f'== boundary rows this grid reads (best_ep == last_ep): {n["boundary"]} of '
          f'{exist} existing runs ({n["mid"]} mid-selected, {n["unres"]} existing but epoch '
          f'unreadable so counted neither way); {n["absent"]} name(s) not scheduled on this target'
          + (' — none' if not bd else ''))
    for k in bd:
        print(f'       - {k}')
    return n, exist


def gvals(rn, metric, part):
    """{group: mean metric over that group's images}, or None if the run isn't scored yet."""
    p = f'{RUNS}/{rn}/eval_{part}{SFX}_per_img.json'
    if not os.path.exists(p):
        return None
    if not quotable(rn, SFX, part):
        NOREC.add(f'{rn}/eval_{part}{SFX or ".best"}')
        return None
    if SFX:
        # An endpoint-convention file whose header lacks ckpt:"final" is a copy of best.pt, not a
        # re-score: the weights may be identical, but no receipt proves it, so flag every user.
        h = f'{RUNS}/{rn}/eval_{part}{SFX}.json'
        if not os.path.exists(h) or json.load(open(h)).get('ckpt') != 'final':
            COPY_ART.add(f'{rn}/eval_{part}{SFX}')
            return None
    gm = {}
    for r in json.load(open(p)):
        if r.get(metric) is not None:
            gm.setdefault(r['group'], []).append(r[metric])
    return {k: float(np.mean(v)) for k, v in gm.items()}


def boot_ci(vals, seed=11):
    v = np.asarray(list(vals), float)
    if len(v) < 3:
        return None
    rg = np.random.default_rng(seed)
    bs = np.array([v[rg.integers(0, len(v), len(v))].mean() for _ in range(NB)])
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def contrast(a, b, ng, s, metric='lat', part='test', boot_seed=13):
    """group-paired a - b, with bootstrap CI over groups.
    Distinguishes "not scored yet" from "scored, but this arm has no such head": the latter
    must never be tallied as a loss (coarsemix has no fine head by construction, so a
    lateral contrast against it is undefined, not negative)."""
    ra, rb = run(a, ng, s), run(b, ng, s)
    ga, gb = gvals(ra, metric, part), gvals(rb, metric, part)
    if ga is None or gb is None:
        return {'why': 'pending'}
    if not ga or not gb:
        miss = rb if not gb else ra
        return {'why': f'no {metric} head in {miss}'}
    ks = sorted(set(ga) & set(gb))
    if len(ks) < 3:
        return {'why': f'only {len(ks)} shared groups'}
    d = np.array([ga[k] - gb[k] for k in ks])
    rg = np.random.default_rng(boot_seed)
    bs = np.array([d[rg.integers(0, len(d), len(d))].mean() for _ in range(NB)])
    return {'d': float(d.mean()),
            'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)),
            'win': float((d > 0).mean()), 'n': len(d), 'thin': len(d) < MIN_CLUSTERS}


def main(part='test'):
    print(f'== {LABEL}: lateral-root Dice (primary), group-level mean over test groups')
    print('   ledgers admitted: ' + ', '.join(
        f'{k}[DONE={v["done"]} admitted@{CKPT}={v["admitted"]} ckptfinal={v["ckptfinal"]}'
        f' srcfinal={v["srcfinal"]} inline={v["inline_best"]}b/{v["inline_final"]}f]'
        for k, v in sorted(REC_BY_LOG.items())))
    print(f'{"arm":16s}' + ''.join(f'{("g" + str(g)):>26s}' for g in GROUPS) + f'{"fullref (one ref, repeats)":>26s}')
    for a in CORE + ABL + ['pretrain']:
        cells = []
        for g in GROUPS + [None]:
            vs = []
            for s in SEEDS:
                rn = run(a, g, s) if g else run('fullref', 0, s)
                d = gvals(rn, 'lat', part)
                if d:
                    vs.append(np.mean(list(d.values())))
            cells.append('        --                    ' if not vs
                         else f'  {np.mean(vs):.4f} (seeds n={len(vs)})      ')
        print(f'{a:16s}' + ''.join(cells))

    print('\n== coarse Dice (saturation evidence; last column = the same fullref arm per row)')
    # 4 dp, like every published cell: a mean printed at 3 dp enters the auditor's source pool as a
    # distinct value (0.679 vs the artefact's 0.6788), so a prose quote of it has two "sources".
    for a in CORE + ['fullref', 'pretrain']:
        cells = []
        for g in GROUPS + [None]:
            vs = []
            for s in SEEDS:
                rn = run(a, g, s) if g else run('fullref', 0, s)
                d = gvals(rn, 'coarse', part)
                if d:
                    vs.append(np.mean(list(d.values())))
            cells.append('  --        ' if not vs else f'  {np.mean(vs):.4f}    ')
        print(f'{a:16s}' + ''.join(cells))

    print(f'\n== gate contrasts: hiermix - {{{", ".join(VS)}}} on laterals, per seed')
    passed_budgets = []
    thin_cells = []
    n_comp = n_skip = 0
    for g in GROUPS:
        ok, na = {}, {}
        for other in VS:
            ok[other], na[other] = 0, 0
            for s in SEEDS:
                c = contrast('hiermix', other, g, s, 'lat', part)
                if c and 'why' in c:
                    na[other] += 1
                    n_skip += 1
                    print(f'  g{g:<4d} vs {other:<15s} s{s}: ({c["why"]})')
                    continue
                sig = 'WIN' if c['lo'] > 0 else ('lost' if c['hi'] < 0 else 'ns')
                if c['lo'] > 0:
                    ok[other] += 1
                n_comp += 1
                if c['thin']:
                    thin_cells.append((g, other, s, c['n']))
                    sig += '*'
                print(f'  g{g:<4d} vs {other:<15s} s{s}: d={c["d"]:+.4f} '
                      f'CI[{c["lo"]:+.4f},{c["hi"]:+.4f}] win={c["win"]:.2f} n={c["n"]} {sig}')
        # an opponent whose metric is structurally undefined here (no such head) is dropped
        # from the requirement instead of being scored as a loss; "not run yet" is never dropped.
        # An opponent with SOME seeds pending must not leave the conjunction either: with
        # `live = na == 0` alone, a tier could "COUNT" having beaten only one of two opponents.
        undef = [o for o in VS if na[o] == len(SEEDS)]
        live = [o for o in VS if na[o] == 0]
        provisional = [o for o in VS if 0 < na[o] < len(SEEDS)]
        both = min([ok[o] for o in live], default=0)
        counts = bool(live) and not provisional and both >= NEED
        if counts:
            passed_budgets.append(g)
        print(f'  -> g{g}: ' + ' '.join(f'{o}={ok[o]}' for o in VS)
              + (f' [dropped from requirement: {",".join(undef)}]' if undef else '')
              + (f' [some seeds pending — verdict provisional: {",".join(provisional)}]'
                 if provisional else '')
              + f' (need >={NEED} of {len(SEEDS)}, fully-scored opponents only) '
                f'{"COUNTS" if counts else "does not count"}')
    print(f'\n== budget points passing the fine-metric criterion: {passed_budgets} '
          f'({"GATE MET" if len(passed_budgets) >= 2 else "GATE NOT MET"} on metric; retention below)  [{LABEL}]')
    # §2.10 asks for "two or more budget points", and that floor does not track the grid's size.
    # Reading it as `min(2, len(GROUPS))` let a one-tier wave (rapeseed schedules only g3) reach a
    # GATE MET on a single budget, which the pre-registered rule never permitted. The verdict line
    # above keeps its exact published wording because §3's provenance notes quote it verbatim; the
    # grid's extent is reported beside it, so a wave that structurally cannot pass says so instead of
    # looking like a gate that was narrowly missed.
    if len(GROUPS) < 2:
        print(f'  grid extent {len(GROUPS)} tier ({GROUPS}): §2.10 needs two, so GATE MET is '
              f'unreachable for this wave whatever these cells do -- the reading is a single-tier '
              f'description')
    # Printed on both branches: a check that goes silent when it finds nothing is indistinguishable
    # from a check that never ran, and here the nothing-case is the wheat case.
    if thin_cells:
        nset = sorted({x[3] for x in thin_cells})
        dec = sorted({f'g{g} vs {o} s{s}' for (g, o, s, _) in thin_cells})
        print(f'  THIN-POOL CAVEAT: {len(thin_cells)}/{n_comp} scored contrast cells resample only '
              f'{"/".join(map(str, nset))} independent units (< {MIN_CLUSTERS}), so their tags are '
              f'DIRECTIONS, not significance claims. They still count toward the pre-registered '
              f'criterion exactly as written (the criterion was fixed before this check existed and '
              f'is not amended by it). Affected: {", ".join(dec)}')
    else:
        print(f'  thin-pool check: 0/{n_comp} scored cells below {MIN_CLUSTERS} clusters '
              f'(+{n_skip} structurally undefined/skipped) — no star needed')

    print('\n== source-domain retention (arb: head_s on 40 source val images)')
    pending = []
    ret_cells = []
    used_anch = set()

    def ep_src(rn):
        """eval_source artifact of `rn` under the active weights convention, or (None, '').
        A *_evalfinal dir holds an endpoint re-score whose file carries no suffix because the
        endpoint weights were installed as best.pt (verified 2026-11-27: 0/146 float tensors
        differ from <run>/final.pt, md5 differs only in ep/args + BN running stats). It is
        admissible only as a 'final' anchor, never as a substitute for a best.pt read."""
        p = f'{RUNS}/{rn}/eval_source{SFX}.json'
        if os.path.exists(p):
            if not SFX:
                return p, ''
            ck = json.load(open(p)).get('ckpt')
            rec = ('srcfinal_' + rn) in REC or f'eval_source{SFX}.json' in ART.get(rn, set())
            if ck == 'final':
                if rec:
                    return p, ''
                NOREC.add(f'{rn}/eval_source{SFX}')
                SRC_COPY.append(f'{rn}: ckpt=final but no srcfinal/ckptfinal receipt yet')
                return p, ' [re-score, NO RECEIPT]'
            # ckpt field absent => the "endpoint" file is a copy of best.pt. Admissible only if the
            # run's stored selection epoch sits on its last epoch, i.e. best.pt IS the endpoint.
            e, l = _best_ep(rn), _last_ep(rn)
            if e is not None and l is not None and e == l:
                SRC_COPY.append(f'{rn}: copy of best.pt admitted as endpoint (best_ep {e} == last '
                                f'{l}); the queued re-score must reproduce it bit-for-bit')
                return p, ' [best-copy, boundary-proved]'
            SRC_COPY.append(f'{rn}: copy of best.pt with best_ep {e} != last {l} => NOT an endpoint '
                            f'read, cell withheld')
            return None, ''
        if SFX:
            q = f'{RUNS}/{rn}/eval_source.json'
            if rn.endswith('_evalfinal') and os.path.exists(q):
                return q, ' [endpoint re-score installed as best.pt]'
        return None, ''

    def anch(s):
        # Same weights, different provenance: m2_srcpt_pretrain_bna_s0's in-queue eval_src
        # OOM'd (2026-11-25 19:50, four concurrent anchor evals collided on its card).
        for cand in (run('pretrain', 0, s), run('pretrain', 0, s) + '_evalfinal'):
            p, note = ep_src(cand)
            if p:
                return json.load(open(p))['src_retention_val_fine_dice'], cand + note
        return None, f'anchor s{s} MISSING'

    anchor, src_note = anch(0)
    if anchor:
        print(f'  pretrain anchor [{src_note}]: {anchor}')
    for g in GROUPS:
        for s in SEEDS:
            src, pnote = ep_src(run('hiermix', g, s))
            anchor, note = anch(s)
            if anchor is None:
                pending.append(f'{note} [{CKPT}]')
                continue
            if s not in used_anch:
                used_anch.add(s)
                if s:
                    print(f'  pretrain anchor s{s} [{note}]: coarse {anchor.get("coarse")}')
            if src is None:
                pending.append(f'hiermix g{g} s{s} no '
                               f'{"admissible " if SFX else ""}eval_source{SFX or ""}.json [{CKPT}]')
                continue
            m = json.load(open(src))['src_retention_val_fine_dice']
            ratio = (m['coarse'] / anchor['coarse']) if m.get('coarse') and anchor.get('coarse') else None
            dm = None if not (m.get('main') and anchor.get('main')) else m['main'] - anchor['main']
            dl = None if not (m.get('lat') and anchor.get('lat')) else m['lat'] - anchor['lat']
            ok = (ratio is not None and ratio >= 0.95 and dm is not None and dl is not None
                  and dm >= -0.02 and dl >= -0.02)
            print(f'  hiermix g{g:<4d} s{s}: coarse {m["coarse"]:.4f} ({ratio:.3f}x anchor) '
                  f'dmain {dm:+.4f} dlat {dl:+.4f} {"OK" if ok else "FORGETTING"}{pnote}')
            ret_cells.append((g, s, ok, 'boundary' if _boundary(run('hiermix', g, s)) else ''))
    # The retention ordinal belongs to the generator: "x OK / y FORGETTING" hand-tallied off this
    # block is the one figure in this section a reader cannot re-derive from a printed line.
    _ok = [f'g{g} s{s}' for g, s, o, _ in ret_cells if o]
    _fg = [f'g{g} s{s}' for g, s, o, _ in ret_cells if not o]
    _bd = [f'g{g} s{s}' for g, s, _o, b in ret_cells if b]
    print(f'  retention tally [{CKPT}]: {len(_ok)} OK / {len(_fg)} FORGETTING of '
          f'{len(ret_cells)} scored cells — OK: ' + (', '.join(_ok) if _ok else 'none') +
          f'; FORGETTING: ' + (', '.join(_fg) if _fg else 'none') +
          '; boundary (best_ep == last_ep, so both conventions read the same weights): '
          + (', '.join(_bd) if _bd else 'none'))
    # Never let a missing artifact read as "no forget": say which cells are absent instead.
    if pending:
        print('  pending/unusable: ' + '; '.join(dict.fromkeys(pending)))
    if COPY_ART:
        print('  !! endpoint cells used as copies of best.pt (no ckptfinal receipt, so quotable '
              'only where best==final is tensor-proven): ' + '; '.join(sorted(COPY_ART)))
    if NOREC:
        print('  !! cells whose artifact exists but has NO DONE receipt yet (row still popping '
              'or eval tail unfinished) — do not quote: ' + '; '.join(sorted(NOREC)))
    if SRC_COPY:
        print('  !! retention (eval_source) endpoint provenance, per cell:')
        for _c in SRC_COPY:
            print('       - ' + _c)
    print_boundary_census()


if __name__ == '__main__':
    part = 'test'
    if '--part' in sys.argv:
        part = sys.argv[sys.argv.index('--part') + 1]
    main(part)
