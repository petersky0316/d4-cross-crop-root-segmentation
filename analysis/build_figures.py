#!/usr/bin/env python
"""CPU-only: build the rewrite's Figures 2--5, the headline table and Supplementary File S2 tables.

Every number is read through the published reporters' own admission rule: paper_table binds the
target, its budgets and its run-name prefix, and gate.gvals/contrast withhold an artefact that has
no DONE receipt of its own. Nothing here re-implements that rule, and nothing is copied out of a
log by hand. Each panel prints its coverage and refuses to write a file drawn from zero cells.

Usage (pheno interpreter, scope by env only):
  python build_figures.py --from-csv
"""
import argparse
import csv
import importlib
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
D4 = HERE.parent / 'datasets' / 'd4'
sys.path.insert(0, str(D4))
FIG = HERE / 'figures'
EVID = HERE / 'evidence'
FIG.mkdir(exist_ok=True)
EVID.mkdir(exist_ok=True)

TARGETS = ['wheat', 'tomato', 'rapeseed']
METRICS = ['coarse', 'main', 'lat']
MLAB = {'coarse': 'Root / non-root', 'main': 'Main root', 'lat': 'Lateral root'}
CONVS = ['best', 'final']
NAME = {'scratch': 'From scratch', 'genpt': 'ImageNet', 'srcpt_finetune': 'Source fine-tuning',
        'coarsemix': 'Coarse-only mixing', 'hiermix': 'Hierarchical replay',
        'fullref': 'Reference, 100 epochs', 'fullref200': 'Reference, 200 epochs',
        'hiermix200': 'Replay, 200 epochs'}
COL = {'scratch': '#7f7f7f', 'genpt': '#4f9dd1', 'srcpt_finetune': '#2f7d32',
       'coarsemix': '#d1a14f', 'hiermix': '#c0392b', 'fullref': '#7f5aa6',
       'fullref200': '#b07fc4', 'hiermix200': '#e07b39'}
BUDGET_FREE = ('fullref', 'fullref200')
# The pairs the manuscript quotes. A pair absent from a target's grid is reported as absent, never
# silently dropped from a denominator.
QUOTE = {
    'wheat': [('srcpt_finetune', 'genpt'), ('genpt', 'scratch'), ('hiermix', 'scratch'),
              ('hiermix', 'srcpt_finetune'), ('hiermix', 'fullref'), ('hiermix', 'fullref200'),
              ('fullref200', 'fullref'), ('hiermix200', 'fullref200')],
    'tomato': [('srcpt_finetune', 'genpt'), ('hiermix', 'scratch'),
               ('hiermix', 'srcpt_finetune'), ('hiermix', 'fullref'), ('hiermix', 'fullref200'),
               ('fullref200', 'fullref')],
    'rapeseed': [('srcpt_finetune', 'genpt'), ('genpt', 'scratch'), ('hiermix', 'scratch'),
                 ('hiermix', 'srcpt_finetune')],
}
PLAB = {('srcpt_finetune', 'genpt'): 'Source fine-tuning $-$ ImageNet',
        ('genpt', 'scratch'): 'ImageNet $-$ scratch',
        ('hiermix', 'scratch'): 'Replay $-$ scratch',
        ('hiermix', 'srcpt_finetune'): 'Replay $-$ source fine-tuning',
        ('hiermix', 'fullref'): 'Replay $-$ reference (100 ep)',
        ('hiermix', 'fullref200'): 'Replay $-$ reference (200 ep)',
        ('fullref200', 'fullref'): 'Reference 200 ep $-$ 100 ep',
        ('hiermix200', 'fullref200'): 'Replay 200 ep $-$ reference 200 ep'}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'pdf.fonttype': 42,
                     'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .7, 'legend.frameon': False})


def bind(target, ckpt):
    """One complete pass per convention: gate fixes the artefact suffix at import time."""
    os.environ['TARGET'] = target
    os.environ['CKPT'] = ckpt
    pt = importlib.reload(sys.modules['paper_table']) if 'paper_table' in sys.modules \
        else importlib.import_module('paper_table')
    g = pt.load(ckpt)
    assert g.PFX == pt.PFX_BY_TARGET[target] and g.CKPT == ckpt, (g.PFX, g.CKPT, target, ckpt)
    return pt, g


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(FIG / f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    assert (FIG / f'{name}.pdf').exists(), name
    print(f'  wrote {FIG.name}/{name}.{{pdf,png}}')


def collect():
    abs_rows, x_rows, skips = [], [], {}
    for t in TARGETS:
        for ck in (['final'] if t == 'rapeseed' else CONVS):
            pt, g = bind(t, ck)
            for a in pt.ARMS:
                for ng in ([0] if a in BUDGET_FREE else pt.slots(a)):
                    for s in pt.SEEDS:
                        rn = g.run(a, ng, s)
                        for m in METRICS:
                            gv = g.gvals(rn, m, 'test')
                            if not gv:
                                k = (t, ck, 'absent-or-unreceipted' if gv is None else 'no-such-head')
                                skips[k] = skips.get(k, 0) + 1
                                continue
                            assert len(gv) <= pt.NTEST, (t, rn, len(gv), pt.NTEST)
                            mu, lo, hi = g.boot_ci(list(gv.values()), seed=11)
                            records = json.loads(Path(f'{g.RUNS}/{rn}/eval_test{g.SFX}_per_img.json').read_text())
                            ni = sum(x.get(m) is not None and x['group'] in gv for x in records)
                            abs_rows.append(dict(target=t, checkpoint=ck, arm=a, budget=ng, seed=s,
                                                 metric=m, mean=mu, low=lo, high=hi,
                                                 groups=len(gv), images=ni, run=rn))
            for a, b in pt.PAIRS:
                budgets = [0] if a in BUDGET_FREE and b in BUDGET_FREE else sorted(
                    set(pt.slots(a)) & set(pt.slots(b)))
                for ng in budgets:
                    for s in pt.SEEDS:
                        for m in METRICS:
                            r = g.contrast(a, b, ng, s, m, 'test')
                            if 'd' not in r:
                                k = (t, ck, r['why'])
                                skips[k] = skips.get(k, 0) + 1
                                continue
                            assert r['n'] <= pt.NTEST, (t, a, b, r['n'])
                            x_rows.append(dict(target=t, checkpoint=ck, arm_a=a, arm_b=b,
                                               budget=ng, seed=s, metric=m,
                                               delta=r['d'], low=r['lo'], high=r['hi'], groups=r['n'],
                                               thin=int(bool(r['thin']))))
    return abs_rows, x_rows, skips


def tally(rows):
    return (sum(r['low'] > 0 for r in rows),
            sum(r['low'] <= 0 <= r['high'] for r in rows),
            sum(r['high'] < 0 for r in rows), len(rows))


def counts(rows, **sel):
    return tally([r for r in rows if all(r[k] == v for k, v in sel.items())])


def style(ax, xlab=None, ylab=None):
    if xlab:
        ax.set_xlabel(xlab)
    if ylab:
        ax.set_ylabel(ylab)
    ax.grid(alpha=.22, lw=.55)


def fig_budget(abs_rows):
    """Fig 2: wheat budget response under the selection-neutral endpoint convention."""
    ck = 'final'
    arms = ('scratch', 'genpt', 'srcpt_finetune', 'coarsemix', 'hiermix', 'fullref', 'fullref200')
    budgets = sorted({r['budget'] for r in abs_rows if r['target'] == 'wheat' and r['budget'] > 0})
    seeds = sorted({r['seed'] for r in abs_rows if r['target'] == 'wheat'})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.8))
    drawn = 0
    for ax, m in zip(axes, METRICS):
        for a in arms:
            per = {(r['budget'], r['seed']): r['mean'] for r in abs_rows
                   if r['target'] == 'wheat' and r['checkpoint'] == ck and r['arm'] == a
                   and r['metric'] == m}
            if not per:
                continue
            if a in BUDGET_FREE:
                v = float(np.mean(list(per.values())))
                ax.axhline(v, ls='--', lw=1.1, color=COL[a])
                continue
            xs = sorted({k[0] for k in per})
            means = [float(np.mean([per[(ng, s)] for s in seeds if (ng, s) in per]))
                     for ng in xs]
            ax.plot(xs, means, '-o', ms=3.4, lw=1.5, color=COL[a])
            for ng in xs:
                ys = [per[(ng, s)] for s in seeds if (ng, s) in per]
                ax.vlines(ng, min(ys), max(ys), color=COL[a], lw=.8, alpha=.65)
                ax.scatter([ng] * len(ys), ys, s=9, color=COL[a], alpha=.4, zorder=3)
            drawn += 1
        style(ax, 'Training groups (of 1244)', MLAB[m] + ' Dice')
        ax.set_xticks(budgets)
    handles = [plt.Line2D([], [], color=COL[a], marker='o' if a not in BUDGET_FREE else None,
                          ls='-' if a not in BUDGET_FREE else '--', ms=3.4, lw=1.4,
                          label=NAME[a]) for a in arms]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=9.8,
               bbox_to_anchor=(.5, .01))
    fig.suptitle('Wheat endpoint performance across independently sampled label budgets',
                 fontsize=10.5, y=1.03)
    fig.subplots_adjust(wspace=.48, bottom=.35, top=.85)
    assert drawn, 'Fig 2 drawn from zero series'
    print(f'  Fig 2 coverage: {drawn} budget-varying arm--metric series, '
          f'{len(BUDGET_FREE) * 3} budget-free reference lines')
    save(fig, 'Figure_2')


def forest(ax, rows, key, labelfn, title):
    """One row per cell: point = paired difference, bar = 95 % group bootstrap interval."""
    ys = []
    for i, r in enumerate(rows):
        y = len(rows) - i
        c = '#2f7d32' if r['low'] > 0 else ('#c0392b' if r['high'] < 0 else '#8f8f8f')
        ax.plot([r['low'], r['high']], [y, y], color=c, lw=1.9, solid_capstyle='butt', zorder=2)
        ax.plot([r['delta']] * 2, [y - .16, y + .16], color=c, lw=1.9, zorder=3)
        ys.append(labelfn(r))
    ax.axvline(0, color='k', lw=.8, zorder=1)
    ax.set_yticks(range(1, len(rows) + 1))
    ax.set_yticklabels(list(reversed(ys)), fontsize=10)
    ax.set_ylim(.4, len(rows) + .6)
    ax.set_title(title, fontsize=10.5)
    ax.grid(axis='x', alpha=.22, lw=.55)


def fig_ceiling(x_rows):
    """Fig 3: reference duration and the 200-epoch replay control, wheat endpoint convention."""
    ck = 'final'
    dur = [r for r in x_rows if r['target'] == 'wheat' and r['checkpoint'] == ck
           and (r['arm_a'], r['arm_b']) == ('fullref200', 'fullref')]
    dur = {f"{r['seed']}|{r['metric']}": r for r in dur}.values()
    dur = sorted(dur, key=lambda r: (METRICS.index(r['metric']), r['seed']))
    twin = [r for r in x_rows if r['target'] == 'wheat' and r['checkpoint'] == ck
            and (r['arm_a'], r['arm_b']) == ('hiermix200', 'fullref200')]
    twin.sort(key=lambda r: (r['budget'], METRICS.index(r['metric']), r['seed']))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 6.4),
                             gridspec_kw={'width_ratios': [1, 1.15]})
    forest(axes[0], list(dur), 'dur',
           lambda r: f'{MLAB[r["metric"]]} · seed {r["seed"]}',
           'Reference: 200 $-$ 100 epochs\n(one run per seed)')
    forest(axes[1], twin, 'twin',
           lambda r: f'{r["budget"]} groups · {MLAB[r["metric"]]} · s{r["seed"]}',
           'Replay 200 ep $-$ reference 200 ep')
    for ax in axes:
        ax.set_xlabel('Paired Dice difference', fontsize=10)
        ax.tick_params(axis='x', labelsize=10)
    fig.suptitle('Wheat training-duration controls at the two smallest label budgets',
                 fontsize=11, y=1.02)
    fig.subplots_adjust(left=.26, right=.99, wspace=1.6, bottom=.1, top=.88)
    assert len(dur) and len(twin), 'Fig 3 drawn from zero cells'
    print(f'  Fig 3 coverage: {len(dur)} reference-duration rows, {len(twin)} 200-epoch '
          f'replay-vs-reference rows')
    save(fig, 'Figure_3')


def fig_cross(abs_rows, x_rows):
    """Fig 4: class-resolved endpoint contrasts at each target's largest primary budget."""
    top = {t: max(r['budget'] for r in x_rows if r['target'] == t) for t in TARGETS}
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(7.4, 4.8))
    for ax, t in zip(axes, TARGETS):
        selected = [('hiermix', 'scratch'), ('hiermix', 'srcpt_finetune'), ('srcpt_finetune', 'genpt')]
        rows = [r for r in x_rows if r['target'] == t and r['checkpoint'] == 'final'
                and r['budget'] == top[t] and (r['arm_a'], r['arm_b']) in selected]
        assert len(rows) == 27, (t, len(rows))
        pairs = selected
        pos, lab, i = [], [], 0
        for p in pairs:
            for m in METRICS:
                sub = [r for r in rows if (r['arm_a'], r['arm_b']) == p and r['metric'] == m]
                if not sub:
                    continue
                i += 1
                ds = [r['delta'] for r in sub]
                pos.append(i)
                lab.append(f'{PLAB[p].replace(" $-$ ", " - ")}\n{MLAB[m]}')
                ax.errorbar(float(np.mean(ds)), i,
                            xerr=[[float(np.mean(ds)) - min(ds)], [max(ds) - float(np.mean(ds))]],
                            fmt='o', ms=4, color='#333333', elinewidth=1, capsize=2.5, zorder=3)
                ax.scatter(ds, [i] * len(ds), s=11, marker='d', color='#c0392b', alpha=.65,
                           zorder=4)
        ax.axvline(0, color='k', lw=.8)
        ax.set_yticks(pos)
        ax.set_yticklabels(lab, fontsize=10)
        ax.tick_params(axis='y', labelleft=ax is axes[0])
        unit = {'wheat': 'groups', 'tomato': 'slot-groups', 'rapeseed': 'batches'}[t]
        ax.set_title(f'{t.capitalize()}\n{top[t]} {unit}', fontsize=10.5)
        ax.set_xlabel('Dice difference', fontsize=10)
        ax.tick_params(axis='x', labelsize=10)
        ax.locator_params(axis='x', nbins=3)
        ax.grid(axis='x', alpha=.22, lw=.55)
    axes[0].invert_yaxis()
    fig.suptitle('Class-resolved endpoint contrasts at the largest primary budgets',
                 fontsize=11, y=1.025)
    fig.subplots_adjust(left=.39, right=.99, wspace=.3, bottom=.12, top=.85)
    assert any(pos), 'Fig 4 drawn from zero cells'
    print('  Fig 4 coverage: ' + ', '.join(
        f'{t} top budget {top[t]} with '
        f'{len([r for r in x_rows if r["target"] == t and r["checkpoint"] == "final" and r["budget"] == top[t] and (r["arm_a"], r["arm_b"]) in selected])} rows'
        for t in TARGETS))
    save(fig, 'Figure_4')


def fig_checkpoint(x_rows):
    """Fig 5: validation-selected versus endpoint contrast values for the same run."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.4))
    for ax, t in zip(axes, ['wheat', 'tomato']):
        inv = {}
        for r in x_rows:
            if r['target'] != t:
                continue
            inv.setdefault((r['arm_a'], r['arm_b'], r['budget'], r['seed'], r['metric']), {}
                           )[r['checkpoint']] = r
        both = [v for v in inv.values() if len(v) == 2]
        flips = [v for v in both if v['best']['low'] > 0 > v['final']['high']
                 or v['final']['low'] > 0 > v['best']['high']]
        for v in both:
            c = COL[v['best']['arm_a']]
            ax.plot(v['best']['delta'], v['final']['delta'], 'o', ms=3.6, color=c, alpha=.7)
        assert both, (t, 'no checkpoint pairs')
        all_delta = [r['delta'] for v in both for r in v.values()]
        lim = min(all_delta), max(all_delta)
        pad = .02 + .08 * (lim[1] - lim[0])
        lo, hi = lim[0] - pad, lim[1] + pad
        ax.plot([lo, hi], [lo, hi], ls=':', lw=.9, color='#555555')
        ax.axhline(0, lw=.7, color='#999999')
        ax.axvline(0, lw=.7, color='#999999')
        style(ax, 'Selected-checkpoint Dice difference', 'Endpoint Dice difference')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f'{t.capitalize()} — {len(both)} paired cells\n'
                     f'{len(flips)} interval-supported reversals', fontsize=10.5)
    handles = [plt.Line2D([], [], marker='o', ls='', color=COL[a], label=NAME[a])
               for a in ('hiermix', 'srcpt_finetune', 'genpt', 'coarsemix', 'fullref200', 'hiermix200')]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=10,
               bbox_to_anchor=(.5, .01))
    fig.suptitle('Checkpoint convention changes the contrast, not only its uncertainty',
                 fontsize=11, y=1.02)
    fig.subplots_adjust(wspace=.5, bottom=.29, top=.8)
    assert both, 'Fig 5 drawn from zero paired cells'
    print(f'  Fig 5 coverage: wheat/tomato paired contrast cells drawn; rapeseed has one '
          f'convention by design and is excluded')
    save(fig, 'Figure_5')


def write_csv(name, rows):
    with (EVID / name).open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'  wrote evidence/{name}: {len(rows)} rows')


def tex_escape(s):
    return s.replace('$-$', '$-$')


def table_results(x_rows):
    """Headline table: endpoint contrasts at each target's largest primary budget."""
    top = {'wheat': 125, 'tomato': 16, 'rapeseed': 3}
    lines = [r for r in x_rows if r['checkpoint'] == 'final' and r['budget'] == top[r['target']]]
    L = ['% Generated by build_figures.py from receipted artefacts; do not edit numbers by hand.',
         '\\begin{table}[htbp]',
         '\\caption{Endpoint contrasts at each target\'s largest primary label budget (wheat 125 '
         'groups, tomato 16 slot-groups, rapeseed three batches). Each cell is the mean paired group '
         'Dice difference over the three trained seeds, with the number of seeds whose 95\\% '
         'interval lies wholly above zero, overlaps zero, or lies wholly below zero. Positive '
         'values favour the first named arm. A dash marks a pair or class that the target grid '
         'does not contain; it is not a zero.}',
         '\\label{tab:results}', '\\centering\\small\\singlespacing',
         '\\setlength{\\tabcolsep}{4pt}',
         '\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.22\\textwidth}'
         '>{\\raggedright\\arraybackslash}p{0.14\\textwidth}'
         '*{3}{>{\\centering\\arraybackslash}p{0.18\\textwidth}}@{}}', '\\toprule',
         'Contrast & Class & Wheat & Tomato & Rapeseed \\\\ \\midrule']
    pairs = [('hiermix', 'scratch'), ('hiermix', 'srcpt_finetune'), ('srcpt_finetune', 'genpt'),
             ('genpt', 'scratch'), ('hiermix', 'fullref')]
    for (a, b) in pairs:
        for j, m in enumerate(METRICS):
            cells = []
            for t in TARGETS:
                sub = [r for r in lines if r['target'] == t and r['arm_a'] == a
                       and r['arm_b'] == b and r['metric'] == m]
                if not sub:
                    cells.append('--')
                else:
                    p, o, n, tot = tally(sub)
                    assert tot == 3, (t, a, b, m, tot)
                    cells.append(f'{np.mean([r["delta"] for r in sub]):+.3f}\\newline '
                                 f'({p}/{o}/{n})')
            head = PLAB[(a, b)] if j == 0 else ''
            L.append(f'{head} & {MLAB[m]} & {" & ".join(cells)} \\\\')
        L.append('\\addlinespace[2pt]')
    L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (HERE / 'table_results.tex').write_text('\n'.join(L) + '\n')
    print('  wrote table_results.tex')


def supplementary(abs_rows, x_rows, skips):
    L = [r'\begingroup\footnotesize\singlespacing', r'\setlength{\tabcolsep}{3pt}',
         r'\begin{longtable}{@{}p{.12\textwidth}p{.22\textwidth}cp{.18\textwidth}p{.18\textwidth}p{.18\textwidth}@{}}',
         r'\caption{Seed-specific absolute Dice: mean [95\% interval]; g and i are contributing groups and images. Budget 0 denotes a budget-free reference.}\label{tab:S-abs}\\',
         r'\toprule Target / checkpoint & Arm / budget & Seed & Coarse & Main & Lateral \\ \midrule\endfirsthead',
         r'\toprule Target / checkpoint & Arm / budget & Seed & Coarse & Main & Lateral \\ \midrule\endhead',
         r'\bottomrule\endfoot']
    keys = sorted({(r['target'], r['checkpoint'], r['arm'], r['budget'], r['seed']) for r in abs_rows})
    lookup = {(r['target'], r['checkpoint'], r['arm'], r['budget'], r['seed'], r['metric']): r for r in abs_rows}
    for t, ck, a, ng, s in keys:
        cells = []
        for m in METRICS:
            r = lookup.get((t, ck, a, ng, s, m))
            cells.append('--' if r is None else f'{r["mean"]:.4f} [{r["low"]:.4f},{r["high"]:.4f}] ' +
                         f'({r["groups"]}g, {r["images"]}i)')
        L.append(f'{t.capitalize()} / {ck} & {NAME[a]} / {ng} & {s} & ' + ' & '.join(cells) + r' \\')
    L += [r'\end{longtable}\endgroup', r'\begingroup\footnotesize\singlespacing',
          r'\setlength{\tabcolsep}{3pt}',
          r'\begin{longtable}{@{}p{.10\textwidth}p{.25\textwidth}p{.15\textwidth}p{.20\textwidth}p{.20\textwidth}@{}}',
          r'\caption{Complete contrast classifications: positive / overlapping / negative of total, over distinct budget--seed cells. These are related cells, not independent replications.}\label{tab:S-x}\\',
          r'\toprule Target & Contrast & Class & Selected & Final \\ \midrule\endfirsthead',
          r'\toprule Target & Contrast & Class & Selected & Final \\ \midrule\endhead', r'\bottomrule\endfoot']
    for t in TARGETS:
        pairs = sorted({(r['arm_a'], r['arm_b']) for r in x_rows if r['target'] == t})
        for a, b in pairs:
            for m in METRICS:
                ent = []
                for ck in CONVS:
                    sub = [r for r in x_rows if r['target'] == t and r['checkpoint'] == ck
                           and r['arm_a'] == a and r['arm_b'] == b and r['metric'] == m]
                    ent.append('not scored' if t == 'rapeseed' and ck == 'best' else
                               ('no head / no cell' if not sub else '%d/%d/%d of %d' % tally(sub)))
                L.append(f'{t.capitalize()} & {NAME[a]} $-$ {NAME[b]} & {MLAB[m]} & ' + ' & '.join(ent) + r' \\')
    L += [r'\end{longtable}\endgroup', r'\subsection*{Coverage}',
          r'\begin{tabular}{@{}llrrr@{}}\toprule Target & Convention & Absolute & Contrasts & Withheld / no head \\ \midrule']
    coverage = []
    for t in TARGETS:
        for ck in (['final'] if t == 'rapeseed' else CONVS):
            na = sum(r['target'] == t and r['checkpoint'] == ck for r in abs_rows)
            nx = sum(r['target'] == t and r['checkpoint'] == ck for r in x_rows)
            sk = sum(v for k, v in skips.items() if k[:2] == (t, ck))
            L.append(f'{t.capitalize()} & {ck} & {na} & {nx} & {sk}' + r' \\')
            coverage.append(dict(target=t, checkpoint=ck, absolute=na, contrasts=nx, skipped=sk))
    L += [r'\bottomrule\end{tabular}', r'\par\smallskip Rapeseed selected checkpoints are not scored by design. Missing fine heads and withheld cells are not zeros. Full-precision seed-specific contrast intervals are in contrasts.csv.']
    (HERE / 'supplementary_tables.tex').write_text('\n'.join(L) + '\n')
    write_csv('coverage.csv', coverage)
    write_csv('skipped.csv', [dict(target=k[0], checkpoint=k[1], reason=k[2], cells=v) for k, v in sorted(skips.items())])
    print('  wrote supplementary_tables.tex')


def claims(x_rows):
    print('\n== manuscript claim inventory (measured)')
    for t in TARGETS:
        for (a, b) in QUOTE[t]:
            for ck in CONVS:
                if t == 'rapeseed' and ck == 'best':
                    continue
                c = counts(x_rows, target=t, arm_a=a, arm_b=b, checkpoint=ck)
                print(f'  {t} {ck:5s} {a:14s} - {b:14s} positive/overlap/negative/total = '
                      f'{c[0]}/{c[1]}/{c[2]}/{c[3]}')
    for t in TARGETS:
        for b in ('fullref', 'fullref200'):
            sub = [r for r in x_rows if r['target'] == t and r['arm_a'] == 'hiermix'
                   and r['arm_b'] == b and r['metric'] == 'lat']
            if not sub:
                print(f'  {t} lateral vs {b}: no quotable cell')
                continue
            lo = min(r['delta'] for r in sub)
            hi = max(r['delta'] for r in sub)
            print(f'  {t} lateral hiermix-{b}: all below zero = '
                  f'{all(r["high"] < 0 for r in sub)} of {len(sub)}; delta range '
                  f'{lo:.4f}..{hi:.4f}')
    inv = {}
    for r in x_rows:
        inv.setdefault((r['target'], r['arm_a'], r['arm_b'], r['budget'], r['seed'],
                        r['metric']), {})[r['checkpoint']] = r
    for t in TARGETS:
        both = [v for v in inv.values() if v.get('best') and v.get('final') and
                v['best']['target'] == t]
        flips = [v for v in both if v['best']['low'] > 0 > v['final']['high']
                 or v['final']['low'] > 0 > v['best']['high']]
        one = [v for v in both if (v['best']['low'] > 0) != (v['final']['low'] > 0)
               or (v['best']['high'] < 0) != (v['final']['high'] < 0)]
        print(f'  {t} checkpoint inventory: {len(both)} paired cells, {len(flips)} sign reversals '
              f'with both intervals excluding zero, {len(one)} one-convention interval flips')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--from-csv', action='store_true', help='render from the supplied audited CSV evidence')
    args = parser.parse_args()
    if args.from_csv:
        def load(name):
            with (EVID / name).open() as fh:
                rows = list(csv.DictReader(fh))
            for r in rows:
                for key in ('budget', 'seed', 'groups', 'images', 'thin'):
                    if key in r:
                        r[key] = int(r[key])
                for key in ('mean', 'delta', 'low', 'high'):
                    if key in r:
                        r[key] = float(r[key])
            return rows
        abs_rows, x_rows = load('absolute.csv'), load('contrasts.csv')
        skips = {(r['target'], r['checkpoint'], r['reason']): int(r['cells']) for r in load('skipped.csv')}
    else:
        abs_rows, x_rows, skips = collect()
    assert abs_rows and x_rows, 'no quotable cells were read'
    write_csv('absolute.csv', abs_rows)
    write_csv('contrasts.csv', x_rows)
    print('  skipped cells by target/convention/reason:')
    for k in sorted(skips):
        print(f'    {k[0]} {k[1]}: {k[2]} -> {skips[k]}')
    table_results(x_rows)
    supplementary(abs_rows, x_rows, skips)
    fig_budget(abs_rows)
    fig_ceiling(x_rows)
    fig_cross(abs_rows, x_rows)
    fig_checkpoint(x_rows)
    claims(x_rows)


if __name__ == '__main__':
    main()
