#!/usr/bin/env python
"""CPU-only: emit the manuscript's results tables from receipted artifacts only.

gate.py owns the admissibility predicate (a file existing is not a DONE receipt), so this
script imports it instead of re-implementing the rule. Every cell gate.py withholds is printed
as `—` and re-listed in the appendix with its reason; an unreceipted number can then never reach
the manuscript by being hand-copied out of a log.

Both checkpoint conventions are read in *separate, complete* passes: gate.py resolves the
artefact suffix from module state fixed at import, and importlib.reload() mutates that same
module object in place, so interleaving the conventions prints one convention's numbers under
both headers (an earlier version of this script did exactly that).

Usage: python paper_table.py                 # wheat -> ../../d4_paper_tables.md
       TARGET=tomato python paper_table.py   # -> ../../d4_paper_tables_tomato.md
"""
import collections
import importlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# One entry per published target. The unit counts and label percentages are NOT stored here: they
# are read from the target's own splits.json, so a table header cannot drift from the split the
# runs were trained on (wheat's 1.2/3.2/6.4/10.0 % reproduce from 15/40/80/125 of 1244 exactly).
TARGET = os.environ.get('TARGET', 'wheat')
# `gate.PFX` decides which run directory a row reads, and gate defaults to `m2_`. Leaving it to the
# ambient env once put wheat's `fullref` row (n191) into a rapeseed table whose whole test split is
# 9 batches — a target's table must not be able to read another target's runs, so the prefix is
# derived here and asserted after import rather than trusted from the caller.
PFX_BY_TARGET = {'wheat': 'm2_', 'tomato': 'm3t_', 'rapeseed': 'm3r_'}
os.environ['PFX'] = PFX_BY_TARGET[TARGET]
# Same binding for the budget axis. A `TARGET=tomato` call that forgot `NG=4,8,16` resolved wheat's
# g15/g40/g80/g125 against `m3t_*` run names: it published a legal-looking 354-line table in which
# 972 of 1008 cells were `— (absent)` and the section headers read `budget g15 (68.2 % of 22
# plants)`. A target's budgets are a property of that target's grid, so they default from TARGET.
NG_BY_TARGET = {'wheat': '15,40,80,125', 'tomato': '4,8,16', 'rapeseed': '3'}
# The published filename belongs to the target too. `TARGET=rapeseed` with D4_TABLES unset used to
# write rapeseed rows into wheat's file, because OUT defaulted independently of TARGET -- a legal
# looking table under the wrong name. A scratch path is still allowed; another target's name is not.
TABLE_BY_TARGET = {'wheat': 'd4_paper_tables.md', 'tomato': 'd4_paper_tables_tomato.md',
                   'rapeseed': 'd4_paper_tables_rapeseed.md'}
OUT = os.environ.get('D4_TABLES') or os.path.join(HERE, '..', '..', TABLE_BY_TARGET[TARGET])
if os.path.basename(OUT) in {n for n in TABLE_BY_TARGET.values() if n != TABLE_BY_TARGET[TARGET]}:
    sys.exit(f'D4_TABLES={OUT} is another target\'s published table (TARGET={TARGET} owns '
             f'{TABLE_BY_TARGET[TARGET]}) -- point it at a scratch path instead')
TGT_FACTS = {
    'wheat': dict(name='Wheat', unit='group', log='m2.log', queue='/tmp/d4_m2_queue'),
    'tomato': dict(name='Tomato', unit='plant', log='m3_tomato.log', queue='/tmp/d4_m3_tomato'),
    'rapeseed': dict(name='Rapeseed', unit='batch', log='m3_rapeseed.log',
                     queue='/tmp/d4_m3_rapeseed'),
}
_SPL = json.load(open(os.path.join(HERE, TARGET, 'splits.json')))
POOL, NTEST, UNIT_WORD = len(_SPL['train']), len(_SPL['test']), TGT_FACTS[TARGET]['unit']


# A published `n9` says how many units the bootstrap resampled, not how many images sit inside
# those units: rapeseed's 9 test units are 15 images and its 3 pool units are 79, so the unit count
# alone lets a reader scale the evidence wrongly. Counted from the manifest, never typed.
_IMGS = collections.Counter(x['group'] for x in json.load(open(
    os.path.join(HERE, TARGET, 'manifest.json'))))


def img_census(units):
    c = [_IMGS.get(u, 0) for u in units]
    return (sum(c), min(c), max(c)) if c else (0, 0, 0)


TEST_IMG, POOL_IMG = img_census(_SPL['test']), img_census(_SPL['train'])
BUDGETS = [int(x) for x in os.environ.get('NG', NG_BY_TARGET[TARGET]).split(',')]
SEEDS = [int(x) for x in os.environ.get('SEEDS', '0 1 2').split()]
ALL_ARMS = ['scratch', 'genpt', 'srcpt_finetune', 'coarsemix', 'hiermix', 'fullref',
            'fullref200', 'hiermix200']
# The 200-epoch twin controls are target-scoped because they were booked per target: `hiermix200`
# (wheat g15) and `fullref200` (wheat and tomato). The lists stay overridable for a one-off read.
ARMS = [a for a in os.environ.get(
    'ARMS', 'scratch genpt srcpt_finetune coarsemix hiermix fullref'
    + (' fullref200' if TARGET in ('wheat', 'tomato') else '')
    + (' hiermix200' if TARGET == 'wheat' else '')).split() if a in ALL_ARMS]
# Which budget blocks an arm legitimately occupies. `fullref`/`fullref200` are budget-free and
# repeat across every block; `hiermix200` occupies only the tiers it was trained at (g15, then g40),
# so letting it sweep all four would publish `— (absent)` for budgets it was never trained at --
# a gap that is a design choice, not an unrun measurement.  A tier that *was* trained but whose
# artefacts are still missing must print as a blank (`not run yet`), which is a different claim.
ARM_NGS = {'hiermix200': [15, 40]} if TARGET == 'wheat' else {}


def slots(arm):
    return ARM_NGS.get(arm, BUDGETS)


# A `*200` row must say what it is, or a reader takes it for a fifth budget point or a renamed
# method: it is the parent arm's own recipe with only `epochs` doubled, booked as a parallel control.
TWIN_ARMS = [a for a in ARMS if a.endswith('200')]
BASE_ARMS = [a for a in ARMS if not a.endswith('200')]
TWIN_NOTE = ('' if not TWIN_ARMS else
             ' ' + ', '.join(f'`{a}`' for a in TWIN_ARMS) + ' are 200-epoch twin controls of '
             + ', '.join(f'`{a[:-3]}`' for a in TWIN_ARMS) + ': same recipe, only `epochs` doubled, '
             'printed as a parallel row and never as a rename of the parent arm. A twin is listed '
             'only in the budget block it was trained at, so its absence from another block is the '
             'design of the control, not an unrun cell.')
METRICS = ['coarse', 'main', 'lat']
ALL_PAIRS = [('srcpt_finetune', 'scratch'), ('srcpt_finetune', 'genpt'),
             ('hiermix', 'srcpt_finetune'), ('hiermix', 'scratch'),
             ('coarsemix', 'srcpt_finetune'), ('genpt', 'scratch'),
             # the fully-annotated ceiling is a claim of its own, so it must be a generated,
             # receipt-gated cell and never a number hand-copied from dual_report.py
             ('hiermix', 'fullref'), ('coarsemix', 'fullref'),
             ('hiermix', 'fullref200'), ('coarsemix', 'fullref200'),
             ('fullref200', 'fullref'),
             # the booked reading for hiermix200 is the epoch swap at its own budget, plus the same
             # 200-epoch comparison against both references (route doc #34 item 五(b))
             ('hiermix200', 'hiermix'), ('hiermix200', 'fullref200'),
             ('hiermix200', 'fullref')]
PAIRS = [p for p in ALL_PAIRS if p[0] in ARMS and p[1] in ARMS]
THIN_RE = re.compile(r'\] (?:WIN|LOSE|ns)\* n\d+$')
KINDS = ('ok', 'absent', 'no-receipt', 'copy-of-best', 'other-blank', 'na')
RANK = {'absent': 0, 'no-receipt': 1, 'copy-of-best': 2, 'other': 3}


def blank_kind(g, rn):
    """Why a cell is blank, decided from the artefact rather than assumed: "not run yet" and
    "run but unreceipted" must never share a counter."""
    if not os.path.exists(f'{g.RUNS}/{rn}/eval_test{g.SFX}_per_img.json'):
        return 'absent'
    if not g.quotable(rn, g.SFX, 'test'):
        return 'no-receipt'
    if g.SFX:
        h = f'{g.RUNS}/{rn}/eval_test{g.SFX}.json'
        if not os.path.exists(h) or json.load(open(h)).get('ckpt') != 'final':
            return 'copy-of-best'
    return 'other'


def load(ckpt):
    os.environ['CKPT'] = ckpt
    import gate
    g = importlib.reload(gate) if 'gate' in sys.modules else gate
    assert g.SFX == ('' if ckpt == 'best' else '.' + ckpt), f'CKPT did not take: {g.SFX!r}'
    assert g.PFX == PFX_BY_TARGET[TARGET], f'PFX {g.PFX!r} is not the prefix of TARGET={TARGET}'
    return g


def cell(g, rn, metric):
    gv = g.gvals(rn, metric, 'test')
    if gv is None:
        return f'— ({blank_kind(g, rn)})'
    if not gv:
        return 'n/a'
    ci = g.boot_ci(list(gv.values()))
    if ci is None:
        return f'too-few-groups ({len(gv)}g)'
    m, lo, hi = ci
    # A run of another target scores a different number of units, and that is the only visible
    # symptom of a prefix mistake (wheat 191 vs rapeseed 9), so it fails here rather than in prose.
    assert len(gv) <= NTEST, (f'{rn} resolves {len(gv)} {UNIT_WORD} groups but TARGET={TARGET} '
                              f'tests {NTEST} — a foreign target run is being read')
    return f'{m:.4f} [{lo:.4f},{hi:.4f}] n{len(gv)}'


def xcell(g, a, b, ng, s, metric):
    r = g.contrast(a, b, ng, s, metric, 'test')
    if 'd' not in r:
        if r['why'] != 'pending':
            return f'n/a ({r["why"]})'
        k = min((blank_kind(g, g.run(a, ng, s)), blank_kind(g, g.run(b, ng, s))), key=lambda x: RANK[x])
        return f'— ({k})'
    tag = 'WIN' if r['lo'] > 0 else ('LOSE' if r['hi'] < 0 else 'ns')
    assert r['n'] <= NTEST, (f'contrast {a}-{b} g{ng} s{s} pairs {r["n"]} groups but '
                             f'TARGET={TARGET} tests {NTEST} — a foreign target run is read')
    # gate.py owns the cluster floor; a starred tag is a direction over a thin pool, not a
    # significance claim, and the cell still counts toward the pre-registered criterion.
    tag += '*' if r.get('thin') else ''
    return f'{r["d"]:+.4f} [{r["lo"]:+.4f},{r["hi"]:+.4f}] {tag} n{r["n"]}'


def budget_audit(g):
    """Every budget must name a grid that exists for this target, and the check prints its own
    coverage: an all-`— (absent)` table is a scope error, not a result, and an override of NG=
    can still point at another wave. A budget whose run directories are absent fails here."""
    names = os.listdir(g.RUNS)
    for ng in BUDGETS:
        n = len([d for d in names if d.startswith(g.PFX) and f'_g{ng}_s' in d])
        assert n, (f'TARGET={TARGET}: no `{g.PFX}*g{ng}_s*` run directory exists — this grid\'s own '
                   f'budgets are NG={NG_BY_TARGET[TARGET]}. A foreign NG= publishes a table whose '
                   f'cells are all withheld, which is a scope bug rather than a finding.')
        print(f'   budget g{ng}: {n} run directories')


def collect():
    """One convention fully read, then the other — never interleaved."""
    out = []
    for ckpt in ('best', 'final'):
        g = load(ckpt)
        abs_, x_ = {}, {}
        for ng in BUDGETS:
            for s in SEEDS:
                for a in ARMS:
                    if ng not in slots(a):
                        continue
                    rn = g.run(a, ng, s)   # one resolver: gate.run owns the b1.0 naming
                    for m in METRICS:
                        abs_[(a, ng, s, m)] = cell(g, rn, m)
                for (a, b) in PAIRS:
                    if ng not in slots(a) or ng not in slots(b):
                        continue
                    for m in METRICS:
                        x_[(a, b, ng, s, m)] = xcell(g, a, b, ng, s, m)
        out.append({'abs': abs_, 'x': x_, 'sfx': g.SFX, 'rec': set(g.REC), 'g': g,
                    'norec': set(g.NOREC), 'copy': set(g.COPY_ART),
                    'cen': dict(g.REC_BY_LOG),
                    'mincl': g.MIN_CLUSTERS})
    return out


def kind_of(v):
    if v.startswith('— (absent'):
        return 'absent'
    if v.startswith('— (no-receipt'):
        return 'no-receipt'
    if v.startswith('— (copy-of-best'):
        return 'copy-of-best'
    if v.startswith('—'):
        return 'other-blank'
    if v.startswith('n/a') or v.startswith('too-few'):
        return 'na'
    return 'ok'


def main():
    clock = subprocess.run(['date', '+%Y-%m-%d %H:%M'],
                           capture_output=True, text=True).stdout.strip()
    P = collect()
    assert P[0]['sfx'] != P[1]['sfx'], 'both conventions resolved to the same suffix'
    budget_audit(P[0]['g'])
    FACT = TGT_FACTS[TARGET]
    # Read from the named ledger's own census, never from len(REC): REC is the union over every
    # admitted log, so the union silently moved this line from m2.log's 187 to 238 once the tomato
    # wave landed. A provenance line has to be checkable with grep on the one file it names.
    _c = P[0]['cen'].get(FACT['log'], {})
    n_done, n_ckpt, n_src = (_c.get(k, 0) for k in ('done', 'ckptfinal', 'srcfinal'))
    n_ib, n_if = (_c.get(k, 0) for k in ('inline_best', 'inline_final'))
    MINCL = P[0]['mincl']
    total = dict.fromkeys(KINDS, 0)
    # A target with no endpoint receipts would otherwise show 378 identical `— (absent)` cells and
    # invite a reader to treat the two columns as replication of one another. Decided from the
    # published cell counts, not from the receipt tags: m3.sh writes `DONE <run> ckpt=final` inline,
    # so a final-only wave has zero `ckptfinal` tags yet a full `final` column — the tag count alone
    # described it as "the final columns are structurally empty", which is the opposite of the truth.
    npub = [sum(1 for d in (p['abs'], p['x']) for v in d.values() if kind_of(v) == 'ok') for p in P]
    if npub[0] and npub[1]:
        CONV = ('Every metric is printed twice: `best` = the pre-registered primary convention '
                '(best.pt), `final` = the selection-neutral re-score of final.pt.')
    elif npub[0]:
        CONV = ('Every metric is printed twice, but this ledger carries **no** `ckptfinal` or '
                '`srcfinal` receipt, so the `final` columns are structurally empty and this table '
                'is **single-convention**: it cannot support a cross-convention robustness claim. '
                '`best` = the pre-registered primary convention (best.pt).')
    elif npub[1]:
        CONV = ('Every metric is printed twice, but this wave was launched with `CKPT=final` '
                '(its validation split is a single unit, so `best.pt` would be a 1-unit model '
                'choice with no information), so the `best` columns are structurally empty and '
                'every published cell below is the **endpoint** read. The table is '
                '**single-convention**: it cannot support a cross-convention robustness claim. '
                '`final` = the selection-neutral re-score of final.pt.')
    else:
        CONV = ('Every metric is printed twice, but **no** cell is receipted yet, so both columns '
                'are structurally empty and nothing in this table may be quoted. '
                '`best` = the pre-registered primary convention (best.pt).')
    L = ['# D4 manuscript tables (generated, not hand-copied)', '',
         f'Generated {clock} by `datasets/d4/paper_table.py` (TARGET={TARGET}), which imports '
         f'`gate.py` so the '
         f'receipt rule lives in one place. {FACT["name"]} test split, leak-free **{UNIT_WORD}** '
         f'units ({NTEST} {UNIT_WORD}s max = {TEST_IMG[0]} images, {TEST_IMG[1]}-{TEST_IMG[2]} per '
         f'unit; labelled pool {POOL} {UNIT_WORD}s = {POOL_IMG[0]} images); group-paired '
         f'bootstrap NB=5000, rng 11 for absolutes and 13 for contrasts. `logs/{FACT["log"]}` '
         f'carries {n_done} DONE lines — leg tags `ckptfinal` {n_ckpt} / `srcfinal` {n_src} '
         f'(the m2 dialect) and inline `ckpt=best` {n_ib} / `ckpt=final` {n_if} (the m3 dialect); '
         f'either dialect makes a cell quotable, and a zero in one is not a gap in the other. '
         + CONV + TWIN_NOTE + ' `—` = withheld (artefact absent, or present without its own DONE receipt, '
         f'or a `.final` file whose header is not `ckpt:final`); `n/a` = that arm has no such '
         f'head by construction, which is never counted as a loss. A blank is not a zero and must '
         f'not be averaged over. Source-domain retention is deliberately not tabulated here: '
         f'`struct_census.py` prints the live count of source headers lacking a `ckpt` field and '
         f'`gate.py` prints the retention matrix, so no such count is copied into this file.', '']
    for sec, title, head in (
            ('abs', 'absolute group-level means (mean [95 % CI])', 'arm'),
            ('x', 'paired contrasts (a − b, group-paired bootstrap)', 'contrast')):
        L += [f'## {title}', '']
        for ng in BUDGETS:
            for s in SEEDS:
                keys = ([(a, ng, s) for a in ARMS if ng in slots(a)] if sec == 'abs'
                        else [(a, b, ng, s) for (a, b) in PAIRS
                              if ng in slots(a) and ng in slots(b)])
                cols = [f'{m} {p}' for m in METRICS for p in ('best', 'final')]
                rows = [f'### budget g{ng} ({ng / POOL * 100:.1f} % of {POOL} {UNIT_WORD}s)'
                        f' — seed {s}'
                        f' — {title}', '',
                        '| ' + head + ' | ' + ' | '.join(cols) + ' |',
                        '|' + '---|' * (len(cols) + 1)]
                cnt = dict.fromkeys(KINDS, 0)
                thin_n = 0
                for k in keys:
                    name = ' − '.join(k[:2]) if sec == 'x' else k[0]
                    row = [f'`{name}`']
                    for m in METRICS:
                        for p in P:
                            v = p[sec][k + (m,)]
                            row.append(v)
                            cnt[kind_of(v)] += 1
                            if THIN_RE.search(v):
                                thin_n += 1
                    rows.append('| ' + ' | '.join(row) + ' |')
                blank = sum(cnt[k] for k in KINDS if k not in ('ok',)) - cnt['na']
                rows += ['', f'coverage: **{cnt["ok"]} published / {blank} blank**'
                         + (' — **UNDECIDED: nothing publishable in this block**'
                            if not cnt['ok'] else '')
                         + f' (run but unreceipted {cnt["no-receipt"]}, `.final` that is a copy of '
                         + f'best {cnt["copy-of-best"]}, not run yet {cnt["absent"]}, other blank '
                         + f'{cnt["other-blank"]}), head absent / too-few-groups {cnt["na"]}'
                         + (f', **thin-pool starred {thin_n}** (< {MINCL} {UNIT_WORD}s)' if thin_n
                            else f', thin-pool starred 0 (< {MINCL} {UNIT_WORD}s)')]
                for kk in KINDS:
                    total[kk] += cnt[kk]
                L += rows + ['']
    merged_no = sorted(P[0]['norec'] | P[1]['norec'])
    merged_cp = sorted(P[0]['copy'] | P[1]['copy'])
    L += ['## Global coverage', '',
          f'published **{total["ok"]}** cells / blank **{total["absent"] + total["no-receipt"] + total["copy-of-best"] + total["other-blank"]}** '
          f'(not yet written {total["absent"]}, written but awaiting its own DONE receipt '
          f'{total["no-receipt"]}, `.final` whose header is not `ckpt:final` '
          f'{total["copy-of-best"]}, unclassified {total["other-blank"]}) / structurally '
          f'absent head {total["na"]}.', '',
          '## Appendix — artefacts present but NOT quotable', '',
          f'* no DONE receipt: **{len(merged_no)}**' + ('' if merged_no else ' (none)'),
          f'* `.final` file whose header is not `ckpt:final`: **{len(merged_cp)}**'
          + ('' if merged_cp else ' (none)')]
    L += [f'  - `{x}`' for x in merged_no + merged_cp]
    L += ['', f'_generated {time.strftime("%H:%M:%S")} by paper_table.py — CPU only: no GPU, no '
          f'writes to {FACT["queue"]}, {FACT["queue"]}.lock or logs/_', '']
    open(OUT, 'w').write('\n'.join(L))
    print(f'wrote {os.path.abspath(OUT)}  published={total["ok"]}'
          f' absent={total["absent"]} no-receipt={total["no-receipt"]}'
          f' copy-of-best={total["copy-of-best"]} other={total["other-blank"]}'
          f' na={total["na"]} noREC={len(merged_no)} copyART={len(merged_cp)}')


if __name__ == '__main__':
    main()
