"""Ablation-family reporter (wheat M2 ablations), CPU-only, receipt-gated.

Why this file exists: `gate.py` names a run `{PFX}{arm}_g{ng}_s{seed}`, so the seed-tagged ablation
directories (`_s1t1`, `_s2t2`) sit outside that resolver, and the ablation arms are in no published
table — which means no generated artefact prints their deltas, and an appendix that quoted one would
quote a number nothing can be checked against. This is the role `lobo_report.py` plays for the folds.

Not a promotion. The detached-coupling variant failed the promotion rule fixed on 2026-11-25
(notebook, M1 ablation block), and §2.10 / §2.13's criterion and branch text are untouched by this
file: no cell here enters the pre-registered criterion, the family tally is an ordinal count over
runs that share an initialisation, and a WIN tag only says a 40-group interval misses zero.

Seed provenance is read, never inferred: pairing is by `config.json`'s `seed` field, because five
`_s1` ablation directories recorded `config.seed == 0`. The suffix is printed beside it so a
mismatch stays visible in the output instead of being silently corrected.

Reuse, not reinvention: admission goes through `gate.quotable` / `gate.gvals` / `gate.REC`, and the
bootstrap is `gate.contrast`'s formula; the self-check recomputes every pair `gate.run()` can name
and asserts the two agree digit for digit.

    CKPT=best PFX=m2_ python ablation_report.py
    CKPT=final PFX=m2_ python ablation_report.py
"""
import glob
import json
import os
import re

import numpy as np

import gate  # module-level: parses the ledgers, fills REC / SFX / NOREC / quotable

RUNS = gate.RUNS
SFX = gate.SFX
CKPT = gate.CKPT
PFX = gate.PFX
FAMS = os.environ.get('ABL_ARMS', ' '.join(gate.ABL)).split()
REF = os.environ.get('REF', 'hiermix')
METRICS = ['coarse', 'main', 'lat']
BOOT_SEED = 13          # gate.contrast's own default — changing it changes the published intervals
SRC_NOTE = 'source axis = 40-image aggregate, no per-image file: difference only, no CI'
# §2.13 item 3, registered on 2026-12-03 before the run named here was booked, says that replicate
# may not add an ablation number. Overridable so the cap stays a printed rule rather than a comment.
CAP_ARG = os.environ.get('CAP_RUNS', 'hiermixD_s1t1')
CAP = {(t.rpartition('_')[0], t.rpartition('_')[2]) for t in CAP_ARG.split() if t}


def cfg(rn):
    p = f'{RUNS}/{rn}/config.json'
    return json.load(open(p)) if os.path.exists(p) else {}


def names(pat):
    return sorted(os.path.basename(d) for d in glob.glob(f'{RUNS}/{pat}'))


def dirs(fam):
    return names(f'{PFX}{fam}_g*_s*')


def suf(rn):
    return rn.split(f'{PFX}{rn.split("_", 2)[1]}_', 1)[-1] if '_' in rn else rn


def ref_for(ng, seed, ep):
    """the reference-arm run at the same budget, same recorded seed, same epochs."""
    return [rn for rn in names(f'{PFX}{REF}_g*_s*')
            if (c := cfg(rn)).get('n_groups') == ng and c.get('seed') == seed
            and c.get('epochs') == ep]


def pair(ra, rb, metric):
    """group-paired ra - rb through gate.gvals, keyed on run names rather than on gate.run()."""
    ga, gb = gate.gvals(ra, metric, 'test'), gate.gvals(rb, metric, 'test')
    if ga is None or gb is None:
        miss = rb if ga is None else ra
        return {'why': f'unreceipted or absent: {miss}', 'missing': miss}
    if not ga or not gb:
        return {'why': f'no {metric} head in {rb if not gb else ra}'}
    ks = sorted(set(ga) & set(gb))
    if len(ks) < 3:
        return {'why': f'only {len(ks)} shared groups'}
    d = np.array([ga[k] - gb[k] for k in ks])
    rg = np.random.default_rng(BOOT_SEED)
    bs = np.array([d[rg.integers(0, len(d), len(d))].mean() for _ in range(gate.NB)])
    return {'d': float(d.mean()), 'lo': float(np.percentile(bs, 2.5)),
            'hi': float(np.percentile(bs, 97.5)), 'n': len(d), 'thin': len(d) < gate.MIN_CLUSTERS}


def cell(r):
    if 'd' not in r:
        return f'n/a ({r["why"]})'
    tag = 'WIN' if r['lo'] > 0 else ('LOSE' if r['hi'] < 0 else 'ns')
    return (f'{r["d"]:+.4f} [{r["lo"]:+.4f},{r["hi"]:+.4f}] {tag}{"*" if r["thin"] else ""} '
            f'n{r["n"]}')


def src_leg(rn):
    """eval_source{SFX}.json of a run, admitted exactly the way gate admits a retention cell."""
    p = f'{RUNS}/{rn}/eval_source{SFX}.json'
    if not os.path.exists(p):
        return None, f'no eval_source{SFX or ".json"} file'
    if not gate.quotable(rn, SFX, 'src'):
        return None, f'eval_source{SFX}.json has no srcfinal receipt'
    d = json.load(open(p))
    if SFX and d.get('ckpt') != 'final':
        return None, f'eval_source{SFX}.json is a copy of the best read'
    return d, f"n={d.get('n')}"


def recipe(rn):
    c = cfg(rn)
    return ', '.join(f'{k}={c[k]}' for k in ('b_dom', 'b_tgt', 'lam_s', 'lam_h', 'hier_detach')
                     if c.get(k) is not None)


def main():
    cells = []          # (fam, rn, metric, result)
    pending, unreceipted, nohead, unpaired = [], [], [], []
    print(f'== wheat M2 ablation families [{CKPT}] — each of {", ".join(FAMS)} minus `{REF}`, at the '
          f'same budget and the same recorded initialisation seed; group-paired cluster bootstrap '
          f'(NB={gate.NB}, MIN_CLUSTERS={gate.MIN_CLUSTERS}; a starred tag resamples a thin pool and '
          f'is a direction, not a claim)')
    print('   ledgers admitted: ' + ', '.join(
        f'{k}[DONE={v["done"]} admitted@{CKPT}={v["admitted"]}]'
        for k, v in sorted(gate.REC_BY_LOG.items())))
    print('   pairing key: `config.json` seed. The directory suffix is printed beside it and never '
          'trusted: five `_s1` ablation dirs recorded config.seed 0.')

    n_dir = n_run = 0
    for fam in FAMS:
        ds = dirs(fam)
        if not ds:
            pending.append(f'{fam} (no {PFX}{fam}_g*_s* directory)')
            print(f'\n-- {fam}: never scheduled — no run directory exists')
            continue
        print(f'\n-- {fam} ({recipe(ds[0])})')
        for rn in ds:
            c = cfg(rn)
            ng, seed, ep = c.get('n_groups'), c.get('seed'), c.get('epochs')
            n_dir += 1
            hits = ref_for(ng, seed, ep)
            if not hits:
                unpaired.append(f'{rn} (config.seed {seed} g{ng} ep{ep}: no {REF} twin)')
                print(f'   {rn:26s} suffix {_s(rn):6s} config.seed {seed} g{ng} ep{ep} — not '
                      f'pairable to a `{REF}` run, so no delta of it is quotable')
                continue
            rb = hits[0]
            got = {}
            for m in METRICS:
                r = pair(rn, rb, m)
                cells.append((fam, rn, m, r))
                got[m] = r
                if 'd' not in r:
                    (nohead if r['why'].startswith('no ') else unreceipted).append(
                        f'{rn}/{m}' + (f' [{r["missing"]}]' if 'missing' in r else ''))
            legs = len([f for f in os.listdir(f'{RUNS}/{rn}') if f.startswith('eval_')])
            print(f'   {rn:26s} suffix {_s(rn):6s} config.seed {seed} g{ng} ep{ep} '
                  f'eval-legs={legs} ref={rb}')
            for m in METRICS:
                print(f'     {m:6s} {cell(got[m])}')
            a, na = src_leg(rn)
            b, nb = src_leg(rb)
            if a is None or b is None:
                unpaired.append(f'{rn} source leg ({na if a is None else nb})')
                print(f'     src    not admissible — {na if a is None else nb}')
            else:
                ha, hb = a['src_retention_val_fine_dice'], b['src_retention_val_fine_dice']
                print('     src    ' + ' '.join(
                    f'd{m} {ha[m] - hb[m]:+.4f}' for m in METRICS
                    if ha.get(m) is not None and hb.get(m) is not None) + f'  ({SRC_NOTE}, {na})')
            n_run += 1

    print('\n== family seed provenance (measured `config.json`, not directory names)')
    for fam in FAMS:
        ds = dirs(fam)
        if not ds:
            print(f'   {fam:11s} 0 runs — never scheduled')
            continue
        cs = [cfg(rn) for rn in ds]
        seeds = [c.get('seed') for c in cs]
        mism = [f'{_s(rn)}->{c.get("seed")}' for rn, c in zip(ds, cs) if _suf_seed(_s(rn)) != c.get('seed')]
        print(f'   {fam:11s} {len(ds)} runs, suffixes {_j(_s(r) for r in ds)} carry config.seed '
              f'{_j(seeds)} = {len(set(seeds))} distinct initialisation seeds over {len(ds)} runs'
              f' (budgets {_j(sorted({c.get("n_groups") for c in cs}))}, epochs '
              f'{_j(sorted({c.get("epochs") for c in cs}))}'
              + (f'; suffix disagrees with the record on {_j(mism)}' if mism else '') + ')')

    n_est = sum(1 for f, r, m, x in cells if 'd' in x)
    def tally(rows):
        for m in METRICS:
            xs = [x for f, r, mm, x in rows if mm == m]
            rs = [x for x in xs if 'd' in x]
            w = sum(1 for x in rs if x['lo'] > 0)
            l = sum(1 for x in rs if x['hi'] < 0)
            print(f'   variant - {REF} {m:6s}: {w} WIN / {len(rs) - w - l} ns / {l} LOSE of '
                  f'{len(rs)} receipted cells ({len(xs) - len(rs)} of {len(xs)} not estimable)')

    print('\n== descriptive tally over the cells printed above — an ordinal count, not a test: no '
          'cell of this family belongs to the pre-registered criterion, and no reading here may '
          'promote a variant above the method arm')
    tally(cells)

    # Both forms are printed because a registered cap is only enforceable if the generator can show
    # the count without the run it caps: `hiermixD _s1t1` was booked after the 2026-11-25 promotion
    # rule, and its cells are the only positive coarse/main reads that family has under either
    # convention, so the pooled line above is quotable only beside this one.
    rest = [(f, r, m, x) for (f, r, m, x) in cells if (f, _s(r)) not in CAP]
    cap_ds = _j(sorted({rn for f, t in CAP for rn in names(f'{PFX}{f}_g*_{t}')}))
    if not cap_ds:
        cap_ds = 'nothing (CAP_RUNS names no directory, so this block repeats the pooled count)'
    print(f'\n== capped tally — the same count without {cap_ds}: a line here that does not drop by '
          "exactly that run's cells is a different pool, not a cap")
    tally(rest)

    print(f'\n== coverage: {n_run}/{n_dir} ablation runs paired to `{REF}`, '
          f'{n_est}/{len(cells)} (run, metric) cells estimable '
          # The complement is printed as a pair, not as a subtraction: prose that says how many cells
          # were withheld must quote a figure a generator prints, or the auditor is right to reject it.
          f'({len(cells) - n_est} of {len(cells)} not estimable)')
    print(f'   units behind that count: {len({(f, cfg(rn).get("seed")) for f, rn, m, x in cells})} '
          f'distinct (family, config.seed) pairs across {n_run} paired runs — the reference arm '
          f'repeats within a family, so a variant resting on two initialisations cannot be read as '
          f'three independent replications')
    _cls('PENDING (never scheduled)', pending)
    _cls('PRESENT BUT UNRECEIPTED (bracketed run is the side with no DONE tag)', unreceipted)
    _cls('NO SUCH HEAD (structural, not a missing run)', nohead)
    _cls('NOT PAIRED (no reference twin, or no admissible source leg)', unpaired)
    if gate.NOREC:
        mine = [x for x in sorted(gate.NOREC) if any(x.startswith(f'{PFX}{f}/') for f in FAMS)]
        print(f'   gate.NOREC entries owned by this family: {len(mine)}'
              + (f' — {_j(mine)}' if mine else ' (every remaining entry belongs to another arm)'))
    nchk, ndiff = selfcheck(cells)
    print(f'   self-check: {nchk} of {len(cells)} (run, metric) cells are name-resolvable by '
          f'gate.run() and were recomputed side by side with gate.contrast; {ndiff} differ'
          + (' -> the reporter interval IS the table interval' if nchk and not ndiff else
             ' -> VACUOUS: no pair was checkable, so this line proves nothing' if not nchk else ''))
    if not cells:
        print('   nothing attempted under this convention: this is the "family not run" case, and a '
              'check that goes silent cannot be told from one that never ran')


def selfcheck(cells):
    """Where gate.run() can name both sides, gate.contrast must print what this file prints."""
    n = diff = 0
    for fam, rn, m, r in cells:
        c = cfg(rn)
        ng, seed = c.get('n_groups'), c.get('seed')
        if rn != gate.run(fam, ng, seed) or seed not in gate.SEEDS or ng not in gate.GROUPS:
            continue
        g = gate.contrast(fam, REF, ng, seed, m, 'test')
        n += 1
        ok = ('d' in r) == ('d' in g) and ('d' not in r or (
            abs(r['d'] - g['d']) < 1e-12 and abs(r['lo'] - g['lo']) < 1e-9
            and abs(r['hi'] - g['hi']) < 1e-9))
        if not ok:
            diff += 1
            print(f'   !! self-check mismatch {rn} {m}: reporter {r} vs gate.contrast {g}')
    return n, diff


def _s(rn):
    """the trailing tag of a run name: s0, s1t1, s2t2, ..."""
    return re.search(r'_(s\S*)$', rn).group(1)


def _suf_seed(tag):
    m = re.match(r's(\d+)', tag)
    return int(m.group(1)) if m else None


def _j(xs):
    return ' '.join(str(x) for x in xs)


def _cls(label, items):
    print(f'   {label}: {len(items)}'
          + ('' if not items else ' — ' + _j(items[:12]) + (' …' if len(items) > 12 else '')))


if __name__ == '__main__':
    main()
