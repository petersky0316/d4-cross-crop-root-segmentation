#!/usr/bin/env python
"""CPU-only: render the Results figures from receipted artifacts, through the same predicates the
published tables use.

Every point comes from gate.gvals / gate.contrast via paper_table's target binding (PFX, budgets,
arms, splits), so a figure cannot show a number the table withholds: an unreceipted or absent run is
skipped here and *counted*, and each figure prints its own coverage -- a panel drawn from zero cells
is an error, not an empty subplot.

Usage (the pheno interpreter; scope via env, never argv):
  python figures.py                      # wheat
  TARGET=tomato python figures.py
  TARGETS="wheat tomato rapeseed" python figures.py --cross
"""
import importlib
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TARGET = os.environ.get('TARGET', 'wheat')
METRICS = ['coarse', 'main', 'lat']
MLABEL = {'coarse': 'Coarse Dice', 'main': 'Main-line Dice', 'lat': 'Lateral-root Dice'}
ARMCOLOR = {'scratch': '#888888', 'genpt': '#4f9dd1', 'srcpt_finetune': '#2f7d32',
            'coarsemix': '#d1a14f', 'hiermix': '#c0392b', 'fullref': '#7f5aa6',
            'fullref200': '#b07fc4', 'hiermix200': '#e07b39', 'hiermixD': '#e88f6a'}
# One run per seed, at every budget: a budget-response curve would draw the same directory four
# times, so these arms enter as a horizontal reference line instead.
BUDGET_FREE = ('fullref', 'fullref200')
PAIRS_LABEL = {'srcpt_finetune': 'vs source-finetuned', 'scratch': 'vs from-scratch'}
# The rapeseed wave is trained --ckpt final (its val split is one group, which cannot select a
# checkpoint), so it has no best-convention receipts at all and a best pass over it is an empty
# figure rather than a negative result. 'final' is the only convention every target shares.
CONV_BY_TARGET = {'wheat': 'best final', 'tomato': 'best final', 'rapeseed': 'final'}
CROSS_CKPT = 'final'
OUTDIR = os.environ.get('FIGDIR') or os.path.join(
    HERE, 'figures', 'cross' if '--cross' in sys.argv else TARGET)


def load(target, ckpt):
    """One convention per paper_table import: gate fixes the artefact suffix at import time, so
    reload -- not a flag -- is what switches conventions (paper_table.py docstring)."""
    os.environ['TARGET'] = target
    os.environ['CKPT'] = ckpt
    pt = importlib.reload(sys.modules['paper_table']) if 'paper_table' in sys.modules \
        else importlib.import_module('paper_table')
    g = pt.load(ckpt)
    assert g.PFX == pt.PFX_BY_TARGET[target], f'{g.PFX} is not the prefix of {target}'
    assert g.CKPT == ckpt, f'CKPT={ckpt} did not take (gate reads {g.CKPT})'
    return pt, g


def save(fig, name):
    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(f'{OUTDIR}/{name}.pdf', bbox_inches='tight')
    fig.savefig(f'{OUTDIR}/{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {OUTDIR}/{name}.{{pdf,png}}')


def fig_curves(pt, g):
    """Budget-response per arm, one panel per metric. Seeds appear as points so a one-seed wobble
    cannot be read as a trend."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    n_series = n_skip = 0
    reasons = {'absent-or-unreceipted': 0, 'no-head': 0}
    for ax, m in zip(axes, METRICS):
        for a in pt.ARMS:
            if a in BUDGET_FREE:
                per = []
                for s in pt.SEEDS:
                    gv = g.gvals(g.run(a, 0, s), m, 'test')
                    if gv:
                        per.append(np.mean(list(gv.values())))
                    else:
                        reasons['absent-or-unreceipted'] += 1
                        n_skip += 1
                if per:
                    ax.axhline(float(np.mean(per)), ls='--', lw=1.2,
                               color=ARMCOLOR.get(a, '#333'),
                               label=f'{a} (flat: 1 run/seed, n={len(per)})')
                    n_series += 1
                continue
            xs, ys = [], []
            twin = len(pt.slots(a)) < len(pt.BUDGETS)
            for ng in pt.slots(a):
                per = []
                for s in pt.SEEDS:
                    rn = g.run(a, ng, s)
                    gv = g.gvals(rn, m, 'test')
                    if gv is None:
                        reasons['absent-or-unreceipted'] += 1
                        n_skip += 1
                    elif not gv:
                        reasons['no-head'] += 1
                        n_skip += 1
                    else:
                        per.append(np.mean(list(gv.values())))
                if per:
                    xs.append(ng)
                    ys.append(per)
                    ax.scatter([ng] * len(per), per, s=13, marker='D' if twin else 'o',
                               color=ARMCOLOR.get(a, '#333'), alpha=.5, zorder=3)
            if ys:
                if twin:
                    # One budget cell only, at twice the epochs: joining it to the curve would make
                    # a 200-epoch control look like the next point on a 100-epoch response.
                    ax.plot([], [], 'D', ms=6, color=ARMCOLOR.get(a, '#333'),
                            label=f'{a} (200 ep, g{xs[0]} only)', zorder=2)
                else:
                    ax.plot(xs, [float(np.mean(y)) for y in ys], '-o', ms=0, lw=1.7,
                            color=ARMCOLOR.get(a, '#333'), label=f'{a} (n={len(xs)})', zorder=2)
                n_series += 1
        ax.set_xticks(pt.BUDGETS)
        ax.set_xlabel(f'target groups ({pt.UNIT_WORD}s) of pool {pt.POOL}')
        ax.set_ylabel(MLABEL[m])
        ax.grid(alpha=.25, lw=.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=7, frameon=False)
    twin_lbl = ('; diamonds = the 200-epoch twin control, trained at one budget cell only'
                if any(len(pt.slots(a)) < len(pt.BUDGETS) for a in pt.ARMS) else '')
    fig.suptitle(f'{pt.TGT_FACTS[pt.TARGET]["name"]}: budget response '
                 f'(checkpoint convention: {g.CKPT}.pt; faint points = individual seeds'
                 f'{twin_lbl})',
                 fontsize=10)
    fig.subplots_adjust(bottom=0.22)
    print(f'  f1 coverage: {n_series} arm series drawn; {n_skip} arm-budget-seed cells skipped '
          f'({reasons["absent-or-unreceipted"]} absent/unreceipted, {reasons["no-head"]} scored but '
          f'no such head)')
    # Asserted before the write: a figure saved from zero cells is a blank panel that can still be
    # captioned, so an empty convention must stop the run instead of leaving a file behind.
    assert n_series, f'no arm produced a single series for TARGET={pt.TARGET} CKPT={g.CKPT}'
    save(fig, f'f1_budget_curves_{g.CKPT}')


def fig_forest(pt, g):
    """The pre-registered criterion, drawn: hiermix − {srcpt_finetune, scratch} on laterals, one row
    per (budget, seed). Colour is the table's own WIN/ns/LOSE tag; `*` marks a thin pool (fewer
    clusters than gate.MIN_CLUSTERS), where a bar is a direction and not a significance claim."""
    rows = [(other, ng, s, g.contrast('hiermix', other, ng, s, 'lat', 'test'))
            for other in ('srcpt_finetune', 'scratch') for ng in pt.BUDGETS for s in pt.SEEDS]
    have = [r for r in rows if 'd' in r[3]]
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(rows) + 1.7))
    ylab, npend, nundef = [], 0, 0
    for i, (other, ng, s, c) in enumerate(rows):
        y = len(rows) - i
        if 'd' not in c:
            if c['why'] == 'pending':
                npend += 1
                ax.axhline(y, color='#e6e6e6', lw=.8)
                ylab.append(f'— (pending) {PAIRS_LABEL[other]} g{ng}/s{s}')
            else:
                nundef += 1
                ylab.append(f'— ({c["why"]}) {PAIRS_LABEL[other]} g{ng}/s{s}')
            continue
        col = '#2f7d32' if c['lo'] > 0 else ('#c0392b' if c['hi'] < 0 else '#888888')
        ax.plot([c['lo'], c['hi']], [y, y], color=col, lw=2.2, solid_capstyle='butt', zorder=2)
        ax.plot([c['d'], c['d']], [y - .18, y + .18], color=col, lw=2.2, zorder=3)
        star = '*' if c['thin'] else ''
        ylab.append(f'{c["d"]:+.3f} [{c["lo"]:+.3f},{c["hi"]:+.3f}]{star} n{c["n"]}  '
                    f'{PAIRS_LABEL[other]} g{ng}/s{s}')
    ax.axvline(0, color='k', lw=.9, zorder=1)
    ax.set_yticks(range(1, len(rows) + 1))
    ax.set_yticklabels(list(reversed(ylab)), fontsize=6.4)
    ax.set_ylim(0.4, len(rows) + 0.6)
    ax.set_xlabel('lateral-root Dice difference, group-paired bootstrap (5000 resamples)')
    ax.grid(axis='x', alpha=.25, lw=.6)
    ax.set_title(f'{pt.TGT_FACTS[pt.TARGET]["name"]}: criterion contrasts on laterals, '
                 f'{g.CKPT}.pt   (* = pool < {g.MIN_CLUSTERS} {pt.UNIT_WORD}s)', fontsize=9)
    print(f'  f2 coverage: {len(have)} of {len(rows)} contrast rows drawn ({npend} pending, '
          f'{nundef} scored-but-undefined)')
    assert len(have), f'no contrast is quotable for TARGET={pt.TARGET} CKPT={g.CKPT}'
    save(fig, f'f2_forest_{g.CKPT}')


def fig_convention(pt):
    """best -> end-of-training for the same run directory. Boundary runs (best.pt holds the last
    epoch) are marked, because their cross-convention agreement is arithmetic and may not be read
    as replication."""
    pts = {}
    convs = [(c, sym) for c, sym in zip(CONV_BY_TARGET[pt.TARGET].split(), ('o', 's'))]
    if len(convs) < 2:
        print(f'  f3 skipped: {pt.TARGET} is scored under one convention only '
              f'({CONV_BY_TARGET[pt.TARGET]}) — no convention pair exists to draw')
        return
    slots = [(a, ng) for a in ('hiermix', 'srcpt_finetune', 'scratch', 'coarsemix')
             for ng in pt.BUDGETS]
    slots += [(a, None) for a in BUDGET_FREE if a == 'fullref']
    for ckpt, sym in convs:
        _pt, g = load(pt.TARGET, ckpt)
        for a, ng in slots:
            for s in pt.SEEDS:
                rn = g.run(a, ng or 0, s)
                gv = g.gvals(rn, 'lat', 'test')
                if gv:
                    pts.setdefault((a, ng, s), {})[sym] = (
                        float(np.mean(list(gv.values()))), g._boundary(rn), rn)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    # A numeric budget axis would make the per-arm offsets invisible (0.07 of a 15-125 range), so
    # the budgets are categories and the jitter is expressed in category units.
    cats = [str(b) for b in pt.BUDGETS] + ['fullref\n(1 run/seed)']
    FB = cats[-1]
    pos = {b: i for i, b in enumerate(cats)}
    jit = {'hiermix': .0, 'srcpt_finetune': .16, 'scratch': -.16, 'coarsemix': .32,
           'fullref': .0}
    n_both = n_one = n_bnd = 0
    for (a, ng, s), d in sorted(pts.items(),
                                key=lambda k: (k[0][0], k[0][1] is None, k[0][1] or 0, k[0][2])):
        x = (pos[FB] if ng is None else pos[str(ng)]) + jit.get(a, 0)
        if len(d) == 2:
            lo, hi = sorted(v for v, _, _ in d.values())
            ax.plot([x, x], [lo, hi], color='#999999', lw=1.1, zorder=1)
            n_both += 1
        else:
            n_one += 1
        for sym, (v, bnd, rn) in d.items():
            col = ARMCOLOR[a]
            ax.plot(x, v, sym, ms=6.5 if sym == 'o' else 7.5, color=col,
                    mfc=col if sym == 'o' else 'white', mew=1.5, zorder=2)
            if bnd:
                n_bnd += 1
                ax.plot(x, v, marker='+', ms=11, mew=1.1, color='#333333', zorder=3)
    if not n_both:
        sys.exit(f'no run is quotable under both conventions for TARGET={pt.TARGET}')
    lo = min(v for d in pts.values() for v, _, _ in d.values())
    hi = max(v for d in pts.values() for v, _, _ in d.values())
    ax.set_ylim(min(lo, hi) - .01, max(lo, hi) + .01)
    ax.set_xlim(-0.6, len(cats) - 0.4)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats)
    ax.set_xlabel(f'target groups ({pt.UNIT_WORD}s)')
    ax.set_ylabel('lateral-root Dice, test')
    ax.set_title(f'{pt.TGT_FACTS[pt.TARGET]["name"]}: checkpoint convention per run\n'
                 f'● = best.pt   □ = final.pt   + = boundary run (best_ep = last_ep)', fontsize=9)
    ax.grid(alpha=.25, lw=.6)
    print(f'  f3 coverage: {len(pts)} run slots scored, {n_both} with both conventions, '
          f'{n_one} with one only, {n_bnd} boundary-convention points marked')
    save(fig, 'f3_convention_pairs')


def fig_cross():
    """Cross-target ordering only. Each panel keeps its own y-scale and names its own unit count: a
    wheat value rests on 191 groups and a rapeseed one on 9 batches, so no shared axis is lawful."""
    data = {}
    for t in os.environ.get('TARGETS', 'wheat tomato rapeseed').split():
        _pt, g = load(t, CROSS_CKPT)
        vals, ncell = {}, {}
        for a in _pt.ARMS:
            for m in METRICS:
                per, npool = [], 0
                for ng in _pt.BUDGETS:
                    for s in _pt.SEEDS:
                        gv = g.gvals(g.run(a, ng, s), m, 'test')
                        npool += 1
                        if gv:
                            per.append(np.mean(list(gv.values())))
                ncell[a] = max(ncell.get(a, 0), len(per))
                if per:
                    vals[(a, m)] = float(np.mean(per))
        # Facts are copied out per target: importlib.reload mutates one module object in place, so
        # holding the reference would label every panel with the last target's split.
        data[t] = (vals, ncell, dict(name=_pt.TGT_FACTS[t]['name'], ntest=_pt.NTEST,
                                     unit=_pt.UNIT_WORD, imgs=_pt.TEST_IMG[0],
                                     arms=list(_pt.ARMS)))
    fig, axes = plt.subplots(1, len(data), figsize=(4.5 * len(data), 3.5))
    for ax, t in zip(np.atleast_1d(axes), data):
        vals, ncell, facts = data[t]
        arms = [a for a in facts['arms'] if any(k[0] == a for k in vals)]
        w = .26
        for j, m in enumerate(METRICS):
            ys = [vals.get((a, m), np.nan) for a in arms]
            ax.bar(np.arange(len(arms)) + (j - 1) * w, ys, w, label=MLABEL[m],
                   color=['#9ecae1', '#a1d99b', '#fc9272'][j])
        ax.set_xticks(np.arange(len(arms)))
        ax.set_xticklabels(arms, rotation=32, ha='right', fontsize=7)
        ax.set_title(f"{facts['name']} — {facts['ntest']} {facts['unit']}s test, "
                     f"{facts['imgs']} images", fontsize=8.5)
        ax.grid(axis='y', alpha=.25, lw=.6)
        if t == list(data)[0]:
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle(f'Arm ordering per target ({CROSS_CKPT}.pt convention — the only convention all '
                 'three share — averaged over receipted budget×seed cells; no pooled denominator)',
                 fontsize=9)
    for t in data:
        print(f'  f4 coverage: {t} -> {len({k[0] for k in data[t][0]})} arms, '
              f'{len(data[t][0])} arm-metric series')
    empty = [t for t in data if not data[t][0]]
    assert not empty, f'target(s) {empty} contributed no series under {CROSS_CKPT}'
    save(fig, 'f4_cross_target_ordering')


def main():
    if '--cross' in sys.argv:
        fig_cross()
        return
    for ckpt in os.environ.get('CKPTS', CONV_BY_TARGET[TARGET]).split():
        pt, g = load(TARGET, ckpt)
        own = g.REC_BY_LOG.get(pt.TGT_FACTS[pt.TARGET]['log'], {})
        # gate.REC is the union over every admitted ledger, so printing its size as "the receipts
        # in this target's log" attributes other waves' rows to it (it did, once).
        print(f'== {TARGET} CKPT={ckpt}: {len(g.REC)} tags across {sorted(g.REC_BY_LOG)}; '
              f'{pt.TGT_FACTS[pt.TARGET]["log"]} alone: DONE={own.get("done")} '
              f'admitted@{ckpt}={own.get("admitted")} | {len(pt.BUDGETS)} budgets, '
              f'{len(pt.ARMS)} arms')
        fig_curves(pt, g)
        fig_forest(pt, g)
    pt, _ = load(TARGET, 'best')
    fig_convention(pt)


if __name__ == '__main__':
    main()
