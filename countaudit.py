#!/usr/bin/env python3
"""Check every "a WIN / b ns / c LOSE" triple and coverage count in the prose against cellcount.py.

`numaudit.py` proves a quoted *metric* came from a receipted artefact; it cannot see a quoted
*count*, which is how a hand-tallied triple can go stale by one cell after a receipt batch and
still look sourced.  This script re-derives the canonical set from `cellcount.py` (and the
generated table footer) and requires every triple in the manuscripts to be a member.

Deliberate limits, printed rather than hidden: "x of y" sentences whose denominator does not come
from these two generators (bootstrap flip lists, sidecar-pair counts, retention runs) are reported
as UNCOVERED, because a checker with a permissive whitelist reads as a check while never failing.

Usage: python countaudit.py            # wheat table, exit 1 if any triple is stale
       WAVE=tomato python countaudit.py
"""
import io
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.join(HERE, '..', '..')
# One canonical table per wave, and the prose says which wave it is quoting with an HTML
# comment (`<!--WAVE:tomato-->`) -- the same convention numaudit.py uses. Defaulting to wheat
# makes the existing behaviour unchanged; pooling both tables instead would let a tomato triple
# pass as wheat, which is the misattribution this auditor exists to catch.
WAVE = os.environ.get('WAVE', 'wheat')
WAVE_TABLES = {'wheat': 'd4_paper_tables.md', 'tomato': 'd4_paper_tables_tomato.md',
               'rapeseed': 'd4_paper_tables_rapeseed.md'}
TABLES = os.path.join(WS, WAVE_TABLES[WAVE])
# gate.py derives its budget axis from PFX, so naming the prefix is enough to scope the census to
# the same grid the prose is quoting.
WAVE_PFX = {'wheat': 'm2_', 'tomato': 'm3t_', 'rapeseed': 'm3r_'}
WAVE_MARK = re.compile(r'<!--\s*WAVE:(\w+)\s*-->')


def wline(path):
    """lineno -> wave tag in force at that line (text keeps the last tag it saw)."""
    cur, out = 'wheat', {}
    for i, ln in enumerate(open(path, encoding='utf-8').read().split('\n'), 1):
        m = WAVE_MARK.search(ln)
        if m:
            cur = m.group(1)
        out[i] = cur
    return out
MS = ['d4_manuscript_results.md', 'd4_manuscript_intro.md',
      'd4_manuscript_discussion.md', 'd4_manuscript_methods.md']
# Denominators that belong to the other auditors (dual_report.py, selgain.py, the sidecar pair
# test) rather than to cellcount.py.  Sentences using them are listed as UNCOVERED, never silently
# accepted: an auditor that whitelists without printing is indistinguishable from one that passed.
OTHER_AUDIT_DENOMS = {216, 204, 191, 60, 54, 50, 48, 44, 41, 40, 38, 36, 33, 30, 29, 27, 26, 24,
                      22, 21, 18, 16, 14, 13, 12, 10, 9, 8, 7, 6, 5, 4, 3, 2}
if len(sys.argv) > 1:
    MS = sys.argv[1:]

_cp = subprocess.run([sys.executable, os.path.join(HERE, 'cellcount.py'), TABLES],
                     capture_output=True, text=True, cwd=HERE,
                     # The child derives the resolver ledger from PFX, so an unscoped call would read
                     # wheat's receipts while this pass audits the tomato or rapeseed prose.
                     env={**os.environ, 'PFX': WAVE_PFX[WAVE]})
if _cp.returncode:
    # A child that refuses mid-print leaves a truncated but parseable-looking stdout; treating that
    # as the canonical set would turn "not checked" into "checked and clean".
    sys.exit(f'cellcount.py refused (rc={_cp.returncode}):\n'
             f'{(_cp.stdout + _cp.stderr)[-800:]}')
out = _cp.stdout
if 'parsed' not in out:
    sys.exit('cellcount.py produced no tallies:\n' + out[-500:])

# --- canonical set -----------------------------------------------------------
# Block-aware parse of the claim-lines section: a `!! BUDGET-FREE` marker voids that contrast's
# pooled (budget x seed x col x conv) triples and replaces them with the DISTINCT ones.  Accepting
# both units is how a x4 pseudo-replication could be quoted and still "pass" the auditor.
triples, pairs = set(), set()
inblock = pending = False
for ln in out.split('== claim lines for Results', 1)[-1].splitlines():
    if '!! BUDGET-FREE' in ln:
        pending = True
        continue
    if re.match(r'^  \S.*cells=', ln):
        inblock, pending = pending, False
    if 'DISTINCT' in ln:
        m = re.search(r'DISTINCT WIN=\s*(\d+) ns=\s*(\d+) LOSE=\s*(\d+).*?of\s+(\d+)\s+receipted', ln)
        if m:
            w, n, l, r = map(int, m.groups())
            triples.add((w, n, l))
            pairs |= {(v, r) for v in (w, n, l) if v}
        m = re.search(r'DISTINCT points=\s*(\d+).*?decisive in both conventions=\s*(\d+) '
                      r'-> same sign\s*(\d+), opposite\s*(\d+)', ln)
        if m:
            p, d, s, o = map(int, m.groups())
            pairs |= {(p, p), (d, p), (s, d), (o, d)}
        continue
    if inblock:
        continue
    # cellcount prints the same statistic in two grammars: the DISTINCT form ends "opposite 0"
    # while the budget-bound per-pair form ends "opposite sign 0".  Parsing only the first left
    # every non-budget-free "14 of 27" claim in UNCOVERED, i.e. an auditor that silently covers
    # less than the generator says.  Reaching here means inblock is False, so a budget-free
    # contrast's pooled points line stays unregistered and only its DISTINCT line is quotable.
    m = re.search(r'points=\s*(\d+).*?decisive in both conventions=\s*(\d+)\s*->\s*same sign\s*(\d+),'
                  r'\s*opposite(?:\s+sign)?\s*(\d+)', ln)
    if m:
        p, d, s, o = map(int, m.groups())
        pairs |= {(p, p), (d, p), (s, d), (o, d)}
    m = re.search(r'cells=\s*(\d+) WIN=\s*(\d+) ns=\s*(\d+) LOSE=\s*(\d+).*?receipted=\s*(\d+)', ln)
    if m:
        c, w, n, l, r = map(int, m.groups())
        triples.add((w, n, l))
        pairs |= {(r, c), (c - r, c)} | {(v, r) for v in (w, n, l) if v}
        continue
    m = re.search(r'(coarse|main|lat)\s+WIN=\s*(\d+) ns=\s*(\d+) LOSE=\s*(\d+).*?of\s+(\d+)\s+receipted', ln)
    if m:
        w, n, l, r = (int(x) for x in m.groups()[1:])
        triples.add((w, n, l))
        pairs |= {(r, 36)} | {(v, r) for v in (w, n, l) if v}

hdr = re.search(r'parsed (\d+) contrast cells.*?WIN\s+(\d+).*?LOSE\s+(\d+).*?ns\s+(\d+).*?'
                r'n/a\s+(\d+).*?absent\s+(\d+)', out, re.S)
if not hdr:
    sys.exit('cellcount header unparsed -- fix this script, do not quote the counts')
tot, cw, cl, cn, cna, cab = (int(x) for x in hdr.groups())
pub = cw + cl + cn
pairs |= {(pub, tot), (cab, tot), (cna, tot)}
print(f'canonical contrast table: {pub} published / {cab} blank / {cna} n-a of {tot}')

gate_census = ''
try:
    # "9 of 51 existing runs" is a gate.py figure, not a cellcount.py one, and importing gate is how
    # the prose gets to quote the printed census and still be checked: leaving it UNCOVERED means a
    # later hand edit of that number passes this auditor silently.  The import is read-only (ledger
    # census, no job started); its own printout is captured and summarised, not streamed.
    os.environ['PFX'], _pfx0 = WAVE_PFX[WAVE], os.environ.get('PFX')
    _buf, _out0 = io.StringIO(), sys.stdout
    sys.stdout = _buf
    try:
        import gate  # noqa: E402
        _cls = gate.boundary_census()
    finally:
        sys.stdout = _out0
        os.environ['PFX'] = _pfx0 if _pfx0 else 'm2_'
    _n = {k: sum(1 for v in _cls.values() if v == k) for k in ('boundary', 'mid', 'unres', 'absent')}
    _ex = _n['boundary'] + _n['mid'] + _n['unres']
    for k in ('boundary', 'mid', 'unres'):
        if _n[k]:
            pairs |= {(_n[k], _ex)}
    pairs |= {(_ex, _ex)}
    gate_census = (f'{_n["boundary"]} boundary / {_n["mid"]} mid-selected / {_n["unres"]} unreadable '
                   f'of {_ex} existing runs, {_n["absent"]} names not scheduled')
except Exception as e:  # a census that cannot be read must not read as "no such claims allowed"
    gate_census = f'UNREADABLE ({e!r}) -- any "x of existing runs" claim lands in UNCOVERED'
print(f'gate boundary census: {gate_census}')

# --- struct_census.py --------------------------------------------------------
# §4.6 quotes two structural denominators ("12 of 12 run directories", "26 of the 120 source-side
# headers") that belong to neither the table nor gate.py.  Listing them as UNCOVERED leaves them
# unchecked by anyone, which is how a stale structural count survives a sync; reading the generator
# is what makes them pinnable.  Registered for the wheat wave only: struct_census buckets by the
# `m2_` prefix, so its grid figures are wheat figures and must not whitelist the same digits in a
# tomato or rapeseed paragraph.
struct_census = 'not read'
if WAVE == 'wheat':
    try:
        sc = subprocess.run([sys.executable, os.path.join(HERE, 'struct_census.py')],
                            capture_output=True, text=True, cwd=HERE).stdout
        m = re.search(r'\(1\) grid coarsemix directories owning a target-side evaluation: '
                      r'(\d+); of these lacking ANY source-side evaluation: (\d+)', sc)
        if m:
            g, l = int(m.group(1)), int(m.group(2))
            pairs |= {(g, g), (l, g)}
            struct_census = f'{l}/{g} coarsemix dirs lacking a source leg'
        for m in re.finditer(r'(best_name|final_name)\s*:\s*(\d+) files, (\d+) missing ckpt', sc):
            n, mm = int(m.group(2)), int(m.group(3))
            pairs |= {(n, n), (mm, n)}
        m = re.search(r'grid only: (\d+) files, (\d+) missing ckpt', sc)
        core = bool(m)
        if m:
            n, mm = int(m.group(1)), int(m.group(2))
            pairs |= {(n, n), (mm, n)}
            struct_census += f', {mm}/{n} grid source headers without ckpt'
        # (1b) and (4) belong to the same generator, and §4.6 quotes both: the M3-target side is the
        # counter-example that keeps the wheat `coarsemix` gap from reading as an evaluator bug, and the
        # directory census is the only released-volume figure the prose is allowed to name.  A missing
        # optional line prints as MISSING rather than passing quietly, so the census line stays honest
        # about which denominators this run actually pinned.
        m = re.search(r'\(1b\) M3-target coarsemix directories owning a target-side evaluation: '
                      r'(\d+); of these lacking ANY source-side evaluation: (\d+)', sc)
        if m:
            g, l = int(m.group(1)), int(m.group(2))
            pairs |= {(g, g), (l, g)}
            struct_census += f', {l}/{g} m3 coarsemix dirs lacking a source leg'
        else:
            struct_census += ', (1b) MISSING'
        m = re.search(r'\(4\) runs/ directories: (\d+) total, (\d+) owning at least one '
                      r'evaluation file \((\d+) of them m2_\*\)', sc)
        if m:
            tot, with_ev, m2n = (int(x) for x in m.groups())
            pairs |= {(tot, tot), (with_ev, tot), (tot - with_ev, tot), (m2n, with_ev), (m2n, tot)}
            struct_census += f', {with_ev}/{tot} dirs with an evaluation ({m2n} m2_*)'
        else:
            struct_census += ', (4) MISSING'
        if not core:
            struct_census = f'UNREADABLE ({sc[-120:]!r})'
    except Exception as e:  # a census that cannot be read must not read as "no such claim allowed"
        struct_census = f'UNREADABLE ({e!r})'
print(f'struct_census: {struct_census}')

flips = re.search(r'(\d+) of (\d+) points receipted under both conventions flip sign', out)
ones = re.search(r'\((\d+) of (\d+) both-convention points', out)
# "x of 792 cells" in prose is the pooled figure; the dedup line gives the distinct denominator, and
# a budget-free contrast inflates the pooled one by its number of budget sections.
dedup = re.search(r'cells\s+(\d+)\s+pooled\s+->\s+(\d+)\s+distinct', out)
if not dedup:
    sys.exit('cellcount.py prints no pooled->distinct cell line -- fix this script, do not quote 792')
pooled_cells, distinct_cells = int(dedup.group(1)), int(dedup.group(2))
print(f'canonical cell units: {pooled_cells} pooled / {distinct_cells} distinct '
      f'({pooled_cells - distinct_cells} duplicate cells from budget-free contrasts)')
if flips and ones:
    nf, np_ = int(flips.group(1)), int(flips.group(2))
    no = int(ones.group(1))
    pairs |= {(np_, np_), (nf, np_), (no, np_), (nf * 2, distinct_cells), (no * 2, distinct_cells),
              (nf * 2, pooled_cells), (no * 2, pooled_cells), (distinct_cells, distinct_cells)}
    print(f'canonical conventions: {nf} flips / {no} one-sided of {np_} points')
else:
    print('WARN: convention-agreement lines not found in cellcount output; point counts uncovered')

foot = ''
if os.path.exists(TABLES):
    foot = open(TABLES, encoding='utf-8').read()
    m = re.search(r'published \*\*(\d+)\*\* cells / blank \*\*(\d+)\*\*.*?'
                  r'awaiting its own DONE receipt (\d+).*?structurally absent head (\d+)', foot, re.S)
    if m:
        pv, ab, wait, na = (int(x) for x in m.groups())
        pairs |= {(pv, pv + ab), (wait, pv + ab), (na, na)}
        print(f'canonical table footer: {pv} published / {ab} blank ({wait} awaiting receipt) / {na} absent head')
    else:
        print('WARN: table footer pattern not found; coverage counters uncovered')
else:
    print(f'WARN: {TABLES} missing; coverage counters uncovered')

# --- range endpoints ---------------------------------------------------------
# A range is the one place where a stale number survives numaudit.py: both endpoints are real
# cell values, just not the min/max of the set the sentence names.  cellcount prints every
# canonical range, so compare the pair, order-insensitively.
ranges = set()
for m in re.finditer(r'([-+]?\d+\.\d{4})\u2026([-+]?\d+\.\d{4})', out):
    a, b = float(m.group(1)), float(m.group(2))
    ranges.add((min(a, b), max(a, b)))
print(f'canonical ranges: {len(ranges)}')

# --- fold cells --------------------------------------------------------------
# A LOBO fold tests ONE batch, so `gate.py` refuses its contrasts (< 3 groups) and `cellcount.py`
# never prints the numbers: they exist only in `lobo_report.py`'s stdout.  Without this block the
# fold subsection's ordinals (`3/4 folds favour ...`) and its fold ranges would be checked by
# nobody while the wave still printed STALE COUNTS: 0.  Wiring mirrors `numaudit.py`'s
# WAVES[...]['fold'] entry so the two auditors read the same reporter with the same env.
FOLD_WAVES = {'rapeseed': dict(script='lobo_report.py',
                               env={'CKPT': 'final', 'NG': '2', 'FOLDS': 'A,B,C,D'})}
fold_fracs, fold_ranges, fold_pairs = set(), set(), set()
if WAVE in FOLD_WAVES:
    cfg = FOLD_WAVES[WAVE]
    fold_out = subprocess.run([sys.executable, os.path.join(HERE, cfg['script'])],
                              capture_output=True, text=True, cwd=HERE,
                              env={**os.environ, **cfg['env']}).stdout
    for m in re.finditer(r'(\d+)/(\d+) folds favour', fold_out):
        fold_fracs.add((int(m.group(1)), int(m.group(2))))
    cov = re.search(r'coverage: (\d+)/(\d+) fold arm cells receipted', fold_out)
    if cov:
        fold_pairs.add((int(cov.group(1)), int(cov.group(2))))
    # a quoted fold range is the min/max of that pair x column's per-fold contributions, so pin the
    # pair itself rather than only its endpoints -- an endpoint-only check would accept a range that
    # silently drops the extreme fold.
    for m in re.finditer(r'mean-of-folds\s+[-+]\d+\.\d{4}\s*\(([^)]*)\)', fold_out):
        vs = [float(x) for x in re.findall(r'[-+]\d+\.\d{4}', m.group(1))]
        if vs:
            fold_ranges.add((min(vs), max(vs)))
    pairs |= fold_pairs          # so an "x of y cells" sentence names the same coverage figure
    print(f'fold reporter ({cfg["script"]}): {len(fold_fracs)} ordinals / '
          f'{len(fold_ranges)} fold ranges / {len(fold_pairs)} coverage pairs')

# --- ablation-family cells ---------------------------------------------------
# The same gap on the other wave: the five wheat ablation arms are in no published table (only the
# six grid arms are), and three of their directories are named `_s1t1` / `_s2t2`, which `gate.run()`
# cannot produce, so `cellcount.py` prints neither their triples nor their deltas.  They exist only in
# `ablation_report.py`'s stdout, exactly as the fold cells exist only in `lobo_report.py`'s.  Without
# this block an ablation appendix would quote a tally that nobody re-derives while this auditor still
# printed STALE COUNTS: 0.
ABL_WAVES = {'wheat': dict(script='ablation_report.py', env={'PFX': 'm2_'},
                           convs=('best', 'final'))}
ABL_TALLY = re.compile(r'(coarse|main|lat)\s*: (\d+) WIN / (\d+) ns / (\d+) LOSE of (\d+) '
                       r'receipted cells \((\d+) of (\d+) not estimable\)')


def abl_harvest(text, where, triples, pairs):
    """The reporter's own tally lines, as {column: (w, ns, l, n, ne, tot)}."""
    rows = {}
    for m in ABL_TALLY.finditer(text):
        met = m.group(1)
        w, ns_, l, n, ne, tot = (int(x) for x in m.groups()[1:])
        # The reporter's own counters must agree before either can pin prose: a tally that lost a
        # cell between its triple and its coverage line is a generator defect, and accepting it
        # here would launder it into the manuscript.
        assert ns_ == n - w - l and ne + n == tot, (
            f'{where} {met}: {w}/{ns_}/{l} of {n} with {ne} not estimable of {tot} does not add up')
        assert met not in rows, f'{where}: column {met} is tallied twice'
        rows[met] = (w, ns_, l, n, ne, tot)
        triples.add((w, ns_, l))
        pairs |= {(n, tot), (ne, tot)}
    return rows


abl_triples, abl_pairs, abl_cells = set(), set(), {}
if WAVE in ABL_WAVES:
    acfg = ABL_WAVES[WAVE]
    for conv in acfg['convs']:
        abl_out = subprocess.run([sys.executable, os.path.join(HERE, acfg['script'])],
                                 capture_output=True, text=True, cwd=HERE,
                                 env={**os.environ, **acfg['env'], 'CKPT': conv}).stdout
        tag = f'[{conv}]'
        # The report prints the tally twice: pooled over every paired run, and again with the replicate
        # §2.13 item 3 registers out of the ablation numbers removed.  Only the pooled block may feed
        # the cell census the coverage line has to equal, and the capped block must reconcile with it
        # cell for cell — otherwise it is a second pool wearing the word "cap".
        pre, sep, post = abl_out.partition('== capped tally')
        where = f'{acfg["script"]} {tag}'
        pooled = abl_harvest(pre, where, abl_triples, abl_pairs)
        capped = abl_harvest(post, where + ' capped', abl_triples, abl_pairs)
        abl_cells[conv] = sum(r[3] for r in pooled.values())
        assert pooled and sep and capped, (
            f'{where}: no capped tally block — the registered exclusion of the seed-repair replicate '
            f'is asserted in prose but printed nowhere, so nothing can check that it holds')
        assert set(capped) == set(pooled), (
            f'{where}: the capped tally covers {sorted(capped)}, the pooled one {sorted(pooled)}')
        for met, (w, ns_, l, n, ne, tot) in capped.items():
            pw, pns, pl, pn, pne, ptot = pooled[met]
            gone = ptot - tot
            assert 0 <= gone <= 1, (
                f'{where} {met}: the cap removed {gone} cells, but the capped run carries at most '
                f'one cell in a column')
            assert (pn - n) + (pne - ne) == gone and (pw - w) + (pns - ns_) + (pl - l) == pn - n, (
                f'{where} {met}: not the pooled line minus that run — {gone} cells left the pool '
                f'while {pn - n} estimable and {pne - ne} withheld changed class')
        cov = re.search(r'coverage: (\d+)/(\d+) ablation runs paired.*?(\d+)/(\d+) \(run, metric\) '
                        r'cells estimable \((\d+) of (\d+) not estimable\)', abl_out, re.S)
        # A missing coverage line is treated as the failure it is: the reporter printed cells but
        # refused to say how many it skipped, which is the vacuous-pass shape this file exists to catch.
        assert cov and conv in abl_cells, (
            f'{acfg["script"]} {tag}: no tally or coverage line in its stdout -- an empty ablation '
            f'pool pins nothing, so this wave cannot be audited as written')
        abl_pairs |= {(int(cov.group(1)), int(cov.group(2))),
                      (int(cov.group(3)), int(cov.group(4))),
                      (int(cov.group(5)), int(cov.group(6)))}
        assert int(cov.group(6)) == len(re.findall(r'^\s+(?:coarse|main|lat)\s+(?:[-+]0|n/a)',
                                                  abl_out, re.M)), (
            f'{acfg["script"]} {tag}: the coverage denominator {cov.group(6)} is not the number of '
            f'(run, metric) cell lines the report printed')
        n_na = len(re.findall(r'^\s+(?:coarse|main|lat)\s+n/a \(', abl_out, re.M))
        assert (int(cov.group(3)), int(cov.group(4))) == (abl_cells[conv], abl_cells[conv] + n_na), (
            f'{acfg["script"]} {tag}: coverage prints {cov.group(3)}/{cov.group(4)} estimable cells, '
            f'but the rows above it sum to {abl_cells[conv]} estimable + {n_na} `n/a`')
        chk = re.search(r'self-check: (\d+) of (\d+) \(run, metric\) cells.*?; (\d+) differ', abl_out)
        # The self-check is what makes a reporter interval the table interval, so a non-zero difference
        # is a hard stop rather than a number prose can quote, and its denominator must be the same
        # cell count the coverage line printed.
        assert chk, f'{acfg["script"]} {tag}: printed no self-check line, so nothing ties it to gate'
        assert chk.group(2) == cov.group(4), (
            f'{acfg["script"]} {tag}: self-check denominators disagree with coverage '
            f'({chk.group(2)} vs {cov.group(4)})')
        assert chk.group(3) == '0', (
            f'{acfg["script"]} {tag}: {chk.group(3)} cells disagree with gate.contrast, so its '
            f'intervals are not the published table\'s')
        abl_pairs.add((int(chk.group(1)), int(chk.group(2))))
        # The independent-unit ceiling, so a sentence that says how much replication stands behind the
        # tally is checked rather than asserted: 17 runs are not 17 observations of anything.
        u = re.search(r'units behind that count: (\d+) distinct \(family, config\.seed\) pairs '
                      r'across (\d+) paired runs', abl_out)
        assert u and int(u.group(2)) == int(cov.group(1)), (
            f'{acfg["script"]} {tag}: no unit ceiling line, or one that disagrees with the paired-run '
            f'count ({u.groups() if u else None} vs {cov.group(1)})')
        abl_pairs.add((int(u.group(1)), int(u.group(2))))
    triples |= abl_triples       # the family tallies join the canonical triple set
    pairs |= abl_pairs
    print(f'ablation reporter ({acfg["script"]}, {" ".join(acfg["convs"])}): {len(abl_triples)} '
          f'tallies / {len(abl_pairs)} count pairs pinned')

# --- scan the prose ----------------------------------------------------------
bad = unc = 0
# Coverage counters. A run that prints only failures cannot tell "every figure in scope matched"
# apart from "no figure was in scope" -- and an empty block, a missing `<!--WAVE:x-->` marker or a
# phrasing that slips past these regexes all look green.  All four numbers are printed below.
pin_t = pin_r = pin_c = seen = n_scope = 0
pin_rf = pin_f = fold_seen = 0    # fold-reporter coverage, printed even when zero
uncovered = []
review = []
scope_files = []      # per-file in-scope line counts: one file silently contributing 0 must show
skipped3 = 0
for f in MS:
    p = os.path.join(WS, f)
    if not os.path.exists(p):
        print(f'skipped {f}: not written yet')
        continue
    tags = wline(p)                                 # lines not in this wave are not audited here
    # Hard-wrapped markdown is the reason this scans a joined string instead of lines: the claim
    # "**5 WIN / 13 ns /\n  0 LOSE**" is one triple, and a per-line regex sees neither half of it.
    # Out-of-scope lines are replaced by a sentence terminator rather than dropped, so a window can
    # never reach across a wave boundary, and `*` is folded to a space so `**48** of 144` is as
    # visible as `48 of 144` -- markup inside a number was the one way a stale count could
    # still read as green.  Offsets map back to the first line of the match for reporting.
    flat, starts, n_file = [], [], 0
    for i, ln in enumerate(open(p, encoding='utf-8').read().split('\n'), 1):
        starts.append((sum(len(x) + 1 for x in flat), i))
        if tags.get(i) != WAVE:
            flat.append('.')
            continue
        n_file += 1
        # `\s+` collapse is not cosmetic: markdown continuation lines are indented, so joining with
        # a space turned `**5 WIN / 13 ns /\n  0 LOSE**` into `13 ns /   0 LOSE`, and the literal
        # ` / ` in the triple regex saw neither half.  The wrap was the defect, the whitespace it
        # leaves behind is the reason a hard-wrapped claim could still read as unpinned-but-green.
        flat.append(re.sub(r'\s+', ' ', ln.replace('*', ' ')).strip())
    flat, off2line = ' '.join(flat), [0] * (sum(len(x) + 1 for x in flat))
    for k, (st, i) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(flat)
        off2line[st:end] = [i] * (end - st)
    n_scope += n_file
    scope_files.append(f'{f} {n_file}')
    for m in re.finditer(r'(\d+) WIN / (\d+) ns / (\d+) LOSE|(\d+) / (\d+) / (\d+) (?:LOSE|WIN)', flat):
        i = off2line[m.start()]
        t = tuple(int(x) for x in m.groups() if x is not None)
        if t not in triples:
            print(f'  STALE TRIPLE  {f}:{i}  {t}  <- cellcount.py prints no such row: '
                  f'{flat[m.start():m.start() + 64]}')
            bad += 1
        else:
            pin_t += 1
    for m in re.finditer(r'([+−-]?\d+\.\d{3,4})\s*(?:\u2026|\.\.\.)\s*([+−-]?\d+\.\d{3,4})', flat):
        i = off2line[m.start()]
        a, b = (x.replace('−', '-').replace('+', '') for x in m.groups())
        if len(a.split('.')[1]) == 3 or len(b.split('.')[1]) == 3:
            skipped3 += 1          # rounded magnitudes: numaudit.py owns those
            continue
        seen += 1
        lo, hi = sorted((float(a), float(b)))
        if (lo, hi) in ranges:
            pin_r += 1
        elif (lo, hi) in fold_ranges:
            pin_r += 1
            pin_rf += 1
        else:
            # may be a budget- or seed-scoped pair (cellcount prints only contrast x column
            # ranges) -- listed for a human read, never counted as a pass or a failure
            review.append(f'{f}:{i} {lo}…{hi}')
    for m in re.finditer(r'(\d+)/(\d+) folds?\b|(\d+) of (?:the )?(\d+) folds?\b', flat):
        i = off2line[m.start()]
        v, tot_ = (int(x) for x in m.groups() if x is not None)
        fold_seen += 1
        if (v, tot_) in fold_fracs or (v, tot_) in fold_pairs:
            pin_f += 1
        else:
            print(f'  STALE FOLD ORDINAL  {f}:{i}  {v}/{tot_} folds  '
                  f'<- lobo_report.py prints no such count: {flat[m.start():m.start() + 64]}')
            bad += 1
    # "44 of *its* 72 cells" is the same claim as "44 of 72 cells" and was invisible here until
    # now: a possessive between the preposition and the denominator is a phrasing choice, not a
    # change in what is being asserted, and the stale 44 (the printed figure is 48) sat behind it.
    for m in re.finditer(r'(\d+) of (?:the |its )?(\d+)[^.]{0,40}?'
                         r'(cells|points|comparisons|receipted|headers|directories)', flat):
        i = off2line[m.start()]
        v, tot_, what = int(m.group(1)), int(m.group(2)), m.group(3)
        known = (v, tot_) in pairs
        if known:
            pin_c += 1
            continue
        if tot_ in OTHER_AUDIT_DENOMS:
            unc += 1      # denominator owned by another auditor, not by this one
            uncovered.append(f'{f}:{i} {v} of {tot_}')
        else:
            print(f'  STALE COUNT   {f}:{i}  {v} of {tot_} {what}  <- no generator figure')
            bad += 1
print(f'\ncanonical: {len(triples)} triples / {len(pairs)} count pairs / {len(ranges)} ranges')
print(f'  IN SCOPE for WAVE={WAVE}: {n_scope} lines ({", ".join(scope_files)}) -- {pin_t} triples, {pin_c} count pairs and '
      f'{pin_r} of {seen} ranges pinned to a generator figure ({pin_rf} of them fold ranges). A zero '
      f'here means the prose was not checked, not that it passed; a triple or pair hidden by markup '
      f'inside the number (`**48** of 144`) is invisible to these regexes by construction.')
if WAVE in FOLD_WAVES or fold_seen:
    print(f'  FOLD ORDINALS: {pin_f} of {fold_seen} "x/y folds" occurrences pinned to the reporter'
          + ('' if fold_seen or not fold_fracs else
             '   <-- UNDECIDED: the reporter printed fold counts but no prose quoted one'))
print(f'  ({skipped3} three-decimal ranges skipped -- rounded magnitudes, owned by numaudit.py)')
print(f'  UNCOVERED "x of y" ({unc}) -- verified by the other auditors, not here:')
for u in uncovered[:20]:
    print(f'    {u}')
if unc > 20:
    print(f'    ... {unc - 20} more')
if review:
    print(f'  RANGE REVIEW ({len(review)}) -- endpoints real, pair not a contrast x column range:')
    for r in review:
        print(f'    {r}')
print(f'STALE COUNTS: {bad}' if bad else 'STALE COUNTS: 0')
sys.exit(1 if bad else 0)
