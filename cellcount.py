#!/usr/bin/env python3
"""Tally the generated contrast table instead of hand-counting it.

Every number in the Results prose that says "n of m cells" must come from here,
because a hand-count over 7 budgets x 3 columns x 2 conventions x 2 controls is
exactly the kind of table where a single misread cell becomes a claim.  Input is
d4_paper_tables.md, which is itself generated through gate.py's quotability rule,
so a blank cell never enters a denominator; `n/a` is structural and is reported
separately rather than folded into "not significant".

Usage: python cellcount.py [path/to/d4_paper_tables.md]
"""
import os
import re
import sys
from collections import defaultdict

COLUMNS = ['coarse', 'main', 'lat']
# gate.py sits beside this file, but runs/ and logs/ live in the working root: keep the two separate
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('D4_ROOT', HERE)
TABLES = (sys.argv[1] if len(sys.argv) > 1
          else os.environ.get('D4_TABLES', os.path.join(HERE, '..', '..', 'd4_paper_tables.md')))

rows = []
budget = seed = None
HEADERS = []
for ln in open(TABLES, encoding='utf-8'):
    m = re.match(r'### budget (\S+) .* seed (\d) .*paired contrasts', ln)
    if m:
        budget, seed = m.group(1), int(m.group(2))
        HEADERS = []
        continue
    if ln.startswith('| contrast'):
        for h in [c.strip() for c in ln.strip().strip('|').split('|')][1:]:
            col, conv = h.split()
            HEADERS.append((col, conv))
        continue
    if not ln.startswith('| `'):
        continue
    cells = [c.strip() for c in ln.strip().strip('|').split('|')]
    name = cells[0].strip('`')
    if '−' not in name:
        continue
    assert len(cells) - 1 == len(HEADERS), (name, cells, HEADERS)
    for i, cell in enumerate(cells[1:]):
        col, conv = HEADERS[i][0], HEADERS[i][1]
        tok = cell.split()
        v = tok[0] if tok and not cell.startswith('—') else None
        # a published cell reads "<delta> [<lo>,<hi>] <verdict> n<groups>"; paper_table.py appends
        # '*' to a verdict whose bootstrap resamples fewer than gate.MIN_CLUSTERS units. The star
        # is a caveat on the tag, not a sixth state, so it is split off here -- but it is counted
        # and printed below, because a tally that silently folds starred cells into the plain ones
        # reports a thin-pool direction as if it were a wheat-sized claim.
        verdict = ('n/a' if cell.startswith('n/a') else
                   'absent' if cell.startswith('—') else
                   tok[2] if len(tok) > 2 else '?')
        star = verdict.endswith('*')
        verdict = verdict.rstrip('*')
        assert verdict in ('WIN', 'LOSE', 'ns', 'n/a', 'absent', '?'), cell
        try:
            val = float(v)
        except (TypeError, ValueError):
            val = None
        rows.append((name, budget, seed, col, conv, verdict, val, star))

n = len(rows)
print(f'parsed {n} contrast cells from {TABLES}')
tally = {st: sum(1 for r in rows if r[5] == st) for st in ('WIN', 'LOSE', 'ns', 'n/a', 'absent', '?')}
assert sum(tally.values()) == n, tally          # a mis-parsed cell must not vanish silently
for state, c in tally.items():
    print(f'  {state:7s} {c:4d}')
n_star = sum(1 for r in rows if r[7])
print(f'  thin-pool starred {n_star:4d}  (verdicts whose bootstrap resamples fewer than gate.py\'s '
      f'MIN_CLUSTERS units -- directions, not significance claims; already counted in the states above)')

print('\n== budget-free contrasts (identical in every budget section, so counted once below) ==')
# A contrast between two arms that never see the label budget (fullref200 − fullref are both trained
# on all 1244 groups) repeats byte-identically in all 4 budget sections, so any cell or point count
# over it is x4 pseudo-replication — that is how "48 WIN / 0 ns" reached the prose for 18 cells.
# Detected from the table, never from a hard-coded arm list: an arm list goes stale the day the grid
# grows a budget-dependent sibling.
def bf_info(name):
    g = [r for r in rows if r[0] == name]
    bs = sorted({r[1] for r in g}, key=lambda b: int(b.lstrip('g')))
    if len(bs) < 2:
        return None
    sig = {b: {(r[2], r[3], r[4]): (r[5], r[6], r[7]) for r in g if r[1] == b} for b in bs}
    return (bs[0], len(bs), sig[bs[0]]) if all(sig[b] == sig[bs[0]] for b in bs) else None


BF = {r[0]: bf_info(r[0]) for r in rows}
bf_names = [nm for nm in sorted(BF) if BF[nm]]
pts_rows = [r for r in rows if not BF[r[0]] or r[1] == BF[r[0]][0]]
print(f'  {len(bf_names)} of {len(BF)} contrast pairs: {", ".join(bf_names) if bf_names else "none"}')
print(f'  cells {n} pooled -> {len(pts_rows)} distinct (duplicate cells dropped: '
      f'{n - len(pts_rows)}); every section below uses the distinct units unless it says "pooled"')

print('\n== verdict tallies (receipted cells, distinct units) ==')
print(f'{"contrast":30s}{"col":7s}{"conv":6s}{"WIN":>5s}{"ns":>4s}{"LOSE":>6s}{"budgets with LOSE":>22s}')
keyed = defaultdict(list)
for r in pts_rows:
    if r[5] in ('WIN', 'ns', 'LOSE'):
        keyed[(r[0], r[3], r[4])].append(r)
for k in sorted(keyed, key=lambda x: (x[0], COLUMNS.index(x[1]), x[2])):
    g = keyed[k]
    lose = [f'{r[1]} s{r[2]}' for r in g if r[5] == 'LOSE']
    print(f'{k[0]:30s}{k[1]:7s}{k[2]:6s}'
          f'{sum(1 for r in g if r[5] == "WIN"):5d}'
          f'{sum(1 for r in g if r[5] == "ns"):4d}'
          f'{sum(1 for r in g if r[5] == "LOSE"):6d}'
          f'{",".join(lose) if lose else "-":>22s}')

print('\n== sign flips between conventions (both CIs exclude 0) ==')
# Unit discipline: a *point* is one (contrast, budget, seed, column) and carries two cells, one per
# checkpoint convention. A flip is a property of a point, so quoting "16 of 792 cells flip" mixes
# units. The point denominator is computed once here and every count below prints both units.
allby = defaultdict(dict)
for r in pts_rows:
    if r[5] in ('WIN', 'ns', 'LOSE'):
        allby[(r[0], r[1], r[2], r[3])][r[4]] = r
both = sum(1 for v in allby.values() if len(v) == 2)
by = defaultdict(dict)
for r in pts_rows:
    if r[5] in ('WIN', 'LOSE'):
        by[(r[0], r[1], r[2], r[3])][r[4]] = r
flips = [(k, v) for k, v in sorted(by.items())
         if len(v) == 2 and {v['best'][5], v['final'][5]} == {'WIN', 'LOSE'}]
if not flips:
    print('  none')
for k, v in flips:
    print(f'  {k[0]:28s} {k[1]} s{k[2]} {k[3]:6s} best {v["best"][5]:4s} '
          f'{v["best"][6]:+.4f} -> final {v["final"][5]:4s} {v["final"][6]:+.4f}')
print(f'  ({len(flips)} of {both} points receipted under both conventions flip sign '
      f'= {2 * len(flips)} of {len(pts_rows)} distinct cells ({n} pooled); '
      f'ns moves are listed separately below)')

print('\n== decisive in one convention only (sign kept, significance bought/sold) ==')
half_sig = [(k, v) for k, v in sorted(allby.items())
            if len(v) == 2 and (v['best'][5] == 'ns') != (v['final'][5] == 'ns')]
if not half_sig:
    print('  none')
for k, v in half_sig:
    print(f'  {k[0]:28s} {k[1]} s{k[2]} {k[3]:6s} best {v["best"][5]:4s} '
          f'{v["best"][6]:+.4f} -> final {v["final"][5]:4s} {v["final"][6]:+.4f}')
print(f'  ({len(half_sig)} of {both} both-convention points, = {2 * len(half_sig)} of {len(pts_rows)} '
      f'distinct cells ({n} pooled); a gate term that is decisive on one side only is UNDECIDED, not a pass)')

print('\n== cells receipted in exactly one convention ==')
half = [(k, v) for k, v in sorted(allby.items()) if len(v) == 1]
print(f'  {len(half)} point(s) with exactly 1 receipted cell — reported as pending, never as ns')
for k, v in half[:12]:
    print(f'    {k[0]:28s} {k[1]} s{k[2]} {k[3]:6s} only {list(v)[0]}')

# A "— (absent)" cell looks exactly like "that run has not finished", which is how a wrong run-name
# resolver hid an entire contrast family for hours (gate.run knew only `fullref`, not `fullref200`).
# Ask the filesystem what each resolved name actually is, so the two cases separate:
#   resolver bug  -> the name the table used has no run dir, but a differently-named run of the same
#                    arm/seed *is* receipted (that is exactly what m2_fullref200_b1.0_s0 looked like)
#   legitimate    -> both sides are simply not finished yet.
print('\n== resolver audit of absent cells (gate.run name vs runs/ and DONE receipts) ==')
sys.path.insert(0, HERE)
import gate as G
# The receipts must come from the ledger of the wave whose table is being counted, and the artefact
# name from that wave's own convention. Hard-wiring m2.log + eval_test.json made this whole section
# vacuous on the rapeseed table: those runs are receipted inline (`DONE <run> ckpt=final`) and scored
# into eval_test.final.json, so every resolved name read "unreceipted" and nothing was tested.
# The default now follows PFX -- the same binding the sibling-alias test below already uses -- because
# an m3 table counted without D4_LOGS printed "ledgers m2.log" and offered wheat's receipts as the
# explanation of another target's absent cells.
PFX_LOGS = {'m2_': ['m2.log'], 'm3t_': ['m3_tomato.log'], 'm3r_': ['m3_rapeseed.log']}
# The ledger default is only honest if the prefix itself belongs to the table being counted: a
# tomato table read with the wheat default resolves `m2_*` names, prints a coherent-looking tally
# and never notices. Bind table <-> prefix and refuse instead, the way paper_table.py guards OUT.
TAB_PFX = {'d4_paper_tables.md': 'm2_', 'd4_paper_tables_tomato.md': 'm3t_',
           'd4_paper_tables_rapeseed.md': 'm3r_'}
_want = TAB_PFX.get(os.path.basename(str(TABLES).split(',')[0]))
if _want and G.PFX != _want:
    sys.exit(f'cellcount: {os.path.basename(str(TABLES))} is the {_want} wave, but PFX={G.PFX!r} '
             f'resolves another target\'s run names -- run it as PFX={_want}')
LOGS = os.environ.get('D4_LOGS', ','.join(PFX_LOGS.get(G.PFX, ['m2.log']))).split(',')
if not os.environ.get('D4_LOGS') and G.PFX not in PFX_LOGS:
    # An unmapped prefix still reads wheat's ledger, so the section has to say so instead of
    # presenting a target's absent cells as if m2.log had explained them.
    print(f'  WARN: PFX={G.PFX!r} has no ledger map -- falling back to m2.log, pass D4_LOGS')
CONV = os.environ.get('D4_CONV', 'best')
EVALFN = 'eval_test.json' if CONV == 'best' else f'eval_test.{CONV}.json'
rec = set()
for lg in LOGS:
    for ln in open(f'{ROOT}/logs/{lg}', encoding='utf-8'):
        m = re.match(r'\[\S+\]\s+DONE\s+(\S+)(?:\s+ckpt=(\w+))?', ln.strip())
        if not m:
            continue
        rec.add(m.group(1))
        if m.group(2) == 'final':
            rec |= {f'ckptfinal_{m.group(1)}', f'srcfinal_{m.group(1)}'}
ALL_RUNS = set(os.listdir(f'{ROOT}/runs'))


def status(arm, ng, seed):
    rn = G.run(arm, ng, seed)
    tag = rn if CONV == 'best' else f'ckptfinal_{rn}'
    if rn in ALL_RUNS:
        return rn, ('scored' if os.path.exists(f'{ROOT}/runs/{rn}/{EVALFN}') and tag in rec
                    else 'unreceipted')
    alt = sorted(r for r in ALL_RUNS
                 if r.startswith(f'{G.PFX}{arm}_') and r.endswith(f'_s{seed}')
                 and r != rn and r in rec
                 # a receipted sibling that carries a *different* budget (`_g15_` vs `_g40_`) is simply
                 # another grid cell, not an alias; only a budget-free name can be the same run under
                 # the wrong resolver, so the test reads the directory name, never the arm list
                 and not re.search(r'_g\d+_', r))
    return rn, (f'no-dir, but receipted alias exists: {alt}' if alt else 'no-dir')


bug = wait = 0
n_abs = sum(1 for r in rows if r[5] == 'absent' and r[3] == 'coarse')
n_scope = sum(1 for r in rows if r[5] == 'absent' and r[3] == 'coarse' and r[4] == CONV)
print(f'  ledgers {",".join(LOGS)}   convention {CONV}   absent coarse cells in the table {n_abs}, '
      f'of which {n_scope} carry this convention'
      + ('' if n_scope else '   <-- UNDECIDED: no absent cell in this convention, so nothing was '
                            'resolver-tested in this pass'))
for name, budget, seed, col, conv, verdict, val, star in rows:
    if verdict != 'absent' or col != 'coarse' or conv != CONV:
        continue                       # one report per row, not per cell
    a, b = [x.strip() for x in name.split('−')]
    ng = budget.lstrip('g')
    (ra, sa), (rb, sb) = status(a, ng, seed), status(b, ng, seed)
    if 'alias exists' in sa + sb:
        print(f'  BUG    {name} {budget} s{seed}: {ra if "alias" in sa else rb} '
              f'-> {sa if "alias" in sa else sb}'); bug += 1
    elif sa == 'scored' and sb == 'scored':
        print(f'  BUG    {name} {budget} s{seed}: both arms receipted and scored, cell still absent')
        bug += 1
    else:
        wait += 1
print(f'  {bug} generator bug(s) / {wait} absent row(s) explained by an unfinished arm')

print('\n== claim lines for Results (quote these counts/ranges, never a hand count) ==')
free = []
per_budget = 0

CLAIMS = ['hiermix − scratch', 'hiermix − srcpt_finetune', 'hiermix − genpt',
          'genpt − scratch', 'srcpt_finetune − scratch', 'srcpt_finetune − genpt',
          'coarsemix − srcpt_finetune', 'hiermix − fullref', 'coarsemix − fullref',
          'hiermix − fullref200', 'coarsemix − fullref200', 'fullref200 − fullref',
          # the booked 200-epoch twin of hiermix (route doc #34 五(b)): its own epoch swap plus the
          # two references at the doubled budget. hiermix200 lives in one budget block only, so it
          # has no pooled form to dedup.
          'hiermix200 − hiermix', 'hiermix200 − fullref200', 'hiermix200 − fullref']
byname = defaultdict(list)
for r in rows:
    byname[r[0]].append(r)
for name in CLAIMS:
    g = byname.get(name)
    if not g:
        print(f'  {name:26s} NOT GENERATED (absent from this target\'s paper_table.PAIRS -- either '
              f'the arm pair is not booked or the target never trains one side)')
        continue
    pts = defaultdict(dict)
    for r in g:
        pts[(r[1], r[2], r[3])][r[4]] = r
    both = same = opp = 0
    for v in pts.values():
        if len(v) == 2 and v['best'][5] in ('WIN', 'LOSE') and v['final'][5] in ('WIN', 'LOSE'):
            both += 1
            same += v['best'][5] == v['final'][5]
            opp += v['best'][5] != v['final'][5]
    t = tally = {st: sum(1 for r in g if r[5] == st) for st in ('WIN', 'ns', 'LOSE', 'n/a', 'absent', '?')}
    dec = [r[6] for r in g if r[5] in ('WIN', 'LOSE') and r[6] is not None]
    rng = f'{min(dec):+.4f}…{max(dec):+.4f}' if dec else 'no decisive cell'
    assert sum(t.values()) == len(g), (name, t, len(g))
    # Reuse the single detector above: a second, local notion of "budget-free" is exactly how two
    # sections of one report can disagree about the same cells.
    info = BF[name]
    if info:
        canon, nb, ref_sig = info
        free.append(name)
        ut = {st: sum(1 for v in ref_sig.values() if v[0] == st)
              for st in ('WIN', 'ns', 'LOSE', 'n/a', 'absent', '?')}
        udec = [v[1] for v in ref_sig.values() if v[0] in ('WIN', 'LOSE') and v[1] is not None]
        urng = f'{min(udec):+.4f}…{max(udec):+.4f}' if udec else 'no decisive cell'
        print(f'  !! BUDGET-FREE {name:22s} identical in all {nb} budget sections -> {len(ref_sig)} '
              f'distinct (seed,col,conv) cells = {len(g) // nb} x {nb} pooled.  Quote DISTINCT:')
        print(f'  {"":26s}DISTINCT WIN={ut["WIN"]} ns={ut["ns"]} LOSE={ut["LOSE"]} n/a={ut["n/a"]} '
              f'absent={ut["absent"]} of {ut["WIN"]+ut["ns"]+ut["LOSE"]} receipted  {urng}')
        for col in COLUMNS:
            uc = {k: v for k, v in ref_sig.items() if k[1] == col}
            ucc = {st: sum(1 for v in uc.values() if v[0] == st)
                   for st in ('WIN', 'ns', 'LOSE', 'n/a', 'absent', '?')}
            print(f'      {col:6s} DISTINCT WIN={ucc["WIN"]:2d} ns={ucc["ns"]:2d} '
                  f'LOSE={ucc["LOSE"]:2d} n/a={ucc["n/a"]:2d} absent={ucc["absent"]:2d} '
                  f'of {ucc["WIN"]+ucc["ns"]+ucc["LOSE"]:2d} receipted  (pooled column x{nb} — do not quote)')
        upts = defaultdict(dict)
        for (seed, col, conv), v in ref_sig.items():
            upts[(seed, col)][conv] = v
        ub = us = uo = 0
        for vv in upts.values():
            if len(vv) == 2 and vv['best'][0] in ('WIN', 'LOSE') and vv['final'][0] in ('WIN', 'LOSE'):
                ub += 1
                us += vv['best'][0] == vv['final'][0]
                uo += vv['best'][0] != vv['final'][0]
        print(f'  {"":26s}DISTINCT points={len(upts)} (seed,col), decisive in both conventions={ub} '
              f'-> same sign {us}, opposite {uo}   (pooled {len(pts)} points = x{nb} of these)')
    # `x of y` in Results prose is this denominator, never a hand sum: prose once read "13 of 14"
    # for a 13 WIN / 2 ns / 1 LOSE tally, i.e. it dropped the ns cells from the count it printed.
    pooled = 'POOLED (pseudo-replicated, see !! above)' if name in free else 'pooled'
    print(f'  {name:26s} {pooled} cells={len(g):3d} WIN={t["WIN"]:3d} ns={t["ns"]:3d} '
          f'LOSE={t["LOSE"]:3d} n/a={t["n/a"]:3d} absent={t["absent"]:3d} '
          f'| receipted={t["WIN"]+t["ns"]+t["LOSE"]:3d} | decisive range {rng}')
    if info:
        print(f'      !! the points/column lines below are pooled x{nb} — the quotable units are the '
              f'DISTINCT lines above')
    print(f'  {"":26s} (budget,seed,col) points={len(pts):3d}, decisive in both conventions={both} '
          f'-> same sign {same}, opposite sign {opp}')
    # A twin arm that exists at two budget tiers has no single quotable tally: a rule that forbids
    # averaging the tiers needs each tier printed, or the prose can only reach them by hand-counting.
    tiers = sorted({r[1] for r in g}, key=lambda b: int(b.lstrip('g')))
    if len(tiers) > 1 and not info:
        per_budget += 1
        for b in tiers:
            gb = [r for r in g if r[1] == b]
            tb = {st: sum(1 for r in gb if r[5] == st)
                  for st in ('WIN', 'ns', 'LOSE', 'n/a', 'absent', '?')}
            deb = [r[6] for r in gb if r[5] in ('WIN', 'LOSE') and r[6] is not None]
            rngb = f'{min(deb):+.4f}…{max(deb):+.4f}' if deb else 'no decisive cell'
            print(f'  {"":6s}by budget {b:6s} cells={len(gb):3d} WIN={tb["WIN"]:3d} ns={tb["ns"]:3d} '
                  f'LOSE={tb["LOSE"]:3d} n/a={tb["n/a"]:3d} absent={tb["absent"]:3d} '
                  f'| receipted={tb["WIN"]+tb["ns"]+tb["LOSE"]:3d} | decisive range {rngb}')
    for col in COLUMNS:
        gc = [r for r in g if r[3] == col]
        tc = {st: sum(1 for r in gc if r[5] == st) for st in ('WIN', 'ns', 'LOSE', 'n/a', 'absent', '?')}
        decc = [r[6] for r in gc if r[5] in ('WIN', 'LOSE') and r[6] is not None]
        rngc = f'{min(decc):+.4f}…{max(decc):+.4f}' if decc else 'no decisive cell'
        print(f'      {col:6s} WIN={tc["WIN"]:2d} ns={tc["ns"]:2d} LOSE={tc["LOSE"]:2d} n/a={tc["n/a"]:2d} '
              f'absent={tc["absent"]:2d}  of {tc["WIN"]+tc["ns"]+tc["LOSE"]:2d} receipted  {rngc}  budgets: '
              f'{" ".join(sorted({r[1] for r in gc}, key=lambda b: int(b.lstrip("g"))))}')

# Coverage: a detector that never fires is indistinguishable from a detector that found nothing, and
# an unreported "every contrast is budget-bound" claim is what let a x4 tally reach the prose once.
print(f'\n  {len(free)} of {len(CLAIMS)} claim contrasts are budget-free (distinct units printed above): '
      f'{", ".join(free) if free else "none — every claim varies across budget sections"}')
# The other direction: a contrast the generator publishes but no claim line quotes is a cell a
# writer can only reach by hand-copying, so name it instead of leaving it unlisted.
unclaimed = sorted(set(BF) - set(CLAIMS))
print(f'  {len(unclaimed)} of {len(BF)} generated contrasts carry no claim line'
      + ('' if not unclaimed else ': ' + ', '.join(unclaimed)))
print(f'  {per_budget} of {len(CLAIMS)} claim contrasts printed a per-budget tally (multi-budget, not '
      f'budget-free); a two-tier claim has no generator row outside those lines')
