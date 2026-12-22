"""Find every metric quoted in the manuscripts that no generated artefact prints.

Two failure modes this catches, both seen in draft v1: a range copied from the wrong reference
arm, and an arm-mean that silently moved when a new receipt landed. A quoted number is allowed
only if the wave's table (`WAVE=wheat|tomato`, default wheat) or `gate.py` (either checkpoint
convention) prints it, or it is
recomputed here from artefacts that carry their own DONE receipt. A per-position check is added
for quoted arm-mean *series*: a slash series must agree with one ARM MEANS row in full. A third
check pins every quoted `X…Y` range to a contrast named in its paragraph, since a pooled set cannot
see a range copied from another reference arm. Two rules keep that last report honest: a source's
identity is the 4-dp digit string it is printed with (0.6788 and 0.6787667 are the same number at the
published precision, and counting them twice makes every honest quote look like a finding), and a
generator's own declared threshold is exempt from attribution but counted on the summary line, since
an exemption the reader cannot see is a silence.
Reads JSON and text only; starts no jobs.

Usage: python numaudit.py            # exits 1 while an unmatched quote remains
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

D4 = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(D4, '..', '..'))
MS = ['d4_manuscript_results.md', 'd4_manuscript_intro.md',
      'd4_manuscript_methods.md', 'd4_manuscript_discussion.md']
# One entry per published wave. The auditor is what keeps prose honest, so a second target's
# numbers are only auditable if the auditor can reach that target's own artefacts; extending only
# the table generator would have left every tomato quote reported as UNMATCHED (or, worse, silently
# matched against a wheat row with the same digits).
WAVES = {
    'wheat': dict(table='d4_paper_tables.md', logs=('m2.log',), runs='m2_*', prefix='m2_',
                  budgets=('g15', 'g40', 'g80', 'g125'), gate={},
                  # `abl` is the ablation-family wiring. The five ablation arms are in no published
                  # table and three of their seed tags (`_s1t1`, `_s2t2`) are outside `gate.run()`'s
                  # name scheme, so the reporter -- not the table -- is where their digits live.
                  # Without it an ablation appendix would be checked against nothing while this
                  # auditor still exited 0.
                  abl=dict(script='ablation_report.py', env={'PFX': 'm2_'}, budget='g40')),
    'tomato': dict(table='d4_paper_tables_tomato.md', logs=('m3_tomato.log',), runs='m3t_*',
                   prefix='m3t_', budgets=('g4', 'g8', 'g16'),
                   gate={'PFX': 'm3t_', 'NG': '4,8,16', 'LABEL': 'tomato M3 grid'}),
    # Rapeseed is final-convention only (its val split is one batch, so `best` would be a
    # 1-group model choice); the default CKPT=best pass therefore legitimately scores 0 cells and
    # the CKPT=final pass carries the whole wave. `runs` stays `m3r_*` so the LOBO folds
    # (`m3rl<f>_...`) cannot leak into the main-grid audit — folds have their own reporter.
    #
    # `fold` is that reporter's wiring: the fold cells are the only rapeseed numbers `gate.py`
    # cannot score (one held-out batch < its 3-group floor), so they are printed by
    # `lobo_report.py` instead.  Their digits must still be auditable, or §3.11 would have to be
    # written outside the marker and escape the check altogether.  The reporter's `g2` budget
    # label keeps them distinguishable from the main grid's `g3` rows in the range check.
    'rapeseed': dict(table='d4_paper_tables_rapeseed.md', logs=('m3_rapeseed.log',), runs='m3r_*',
                     prefix='m3r_', budgets=('g3',),
                     gate={'PFX': 'm3r_', 'NG': '3', 'LABEL': 'rapeseed M3 grid'},
                     fold=dict(script='lobo_report.py',
                              env={'CKPT': 'final', 'NG': '2', 'FOLDS': 'A,B,C,D'},
                              budget='g2')),
}
WAVE = os.environ.get('WAVE', 'wheat')
W = WAVES[WAVE]
BUDGETS = W['budgets']
# Which evidence a quote is checked against is decided *in the manuscript*, by an HTML comment
# (`<!--WAVE:tomato-->`) that switches the active wave. Text keeps the last tag, so a tomato
# paragraph written outside the marked block is audited against wheat numbers and fails loud
# rather than escaping the check; a stray marker therefore cannot silently whitelist a figure.
WAVE_MARK = re.compile(r'<!--\s*WAVE:(\w+)\s*-->')


def ms_lines(f):
    path = os.path.join(PROJ, f)
    return open(path, encoding='utf-8').read().split('\n')


def wave_tags(f):
    cur, out = 'wheat', {}
    for i, line in enumerate(ms_lines(f), 1):
        m = WAVE_MARK.search(line)
        if m:
            cur = m.group(1)
        out[i] = cur
    return out


WLINE = {f: wave_tags(f) for f in MS}
ARMS = ('coarsemix', 'hiermix', 'fullref', 'fullref200', 'genpt', 'scratch', 'srcpt_finetune')
COLS = ('coarse', 'main', 'lat')
RET = ('main', 'lat', 'seed', 'hypo', 'leaf', 'petiole', 'coarse', 'any_org')
# ablations share --arm hiermix, so arm means may only pool exact m2_<arm>_<budget>_s<012> runs
MATCH_PAIRS = [('coarsemix', 'hiermix')]   # the arm-mean series the prose quotes
# `[a-z0-9]+` alone truncates `m2_srcpt_finetune_g40_s0` to no-match, which drops that arm from the
# arm-mean census entirely; the longer class is safe because the `arm in ARMS` guard below rejects
# a sidecar name (`ckptfinal_hiermix`) that the looser pattern now also parses.
GRID_RUN = re.compile(
    rf'^{W["prefix"]}(?P<arm>[a-z0-9]+(?:_[a-z0-9]+)*)_(?P<budget>g\d+)_s(?P<seed>\d)$')


def variants(v):
    return {f'{v:.{dp}f}' for dp in (1, 2, 3, 4)}


# A tool's own declared constant quoted in prose is not a measurement, so the provenance check must
# not demand a cell that produced it. Anchored on the declaration wording, not on a bare number
# after "= ": a whitelist keyed on any digit in any header would suppress real findings.
THRESHOLD = re.compile(r'knife-edge window \|lo\| <= (0\.\d{2,4})')



_FOLD = {}


def fold_report():
    """The fold reporter's stdout, fetched once (empty for a wave with no fold wiring).

    `gate.py` refuses these contrasts by construction (its cluster bootstrap needs >= 3 groups and
    a fold tests one batch), so the reporter is the only artefact that prints them.  Both the value
    pool and the range attribution below read this one string, so a quote cannot be legal in the
    pool and unpinnable in the range check at the same time.
    """
    if 'out' not in _FOLD:
        if not W.get('fold'):
            _FOLD['out'] = ''
        else:
            cfg = W['fold']
            r = subprocess.run([sys.executable, cfg['script']], capture_output=True, text=True,
                               cwd=D4, env={**os.environ, **W['gate'], **cfg['env']})
            _FOLD['out'] = r.stdout
    return _FOLD['out']


_ABL = {}


def abl_report(conv='best'):
    """`ablation_report.py`'s stdout for one checkpoint convention, fetched once.

    The reporter is the only artefact that prints an ablation delta: `cellcount.py` reads the
    published tables and the ablation arms are not in them, and `gate.run()` cannot name a
    seed-tagged directory at all.  Both conventions are read because `gate.py` itself is read both
    ways below -- the digits of either leg are quotable provenance; only the primary leg feeds the
    range pool, which is what keeps a `best` range from being justified by an endpoint row.
    """
    if not W.get('abl'):
        return ''
    if conv not in _ABL:
        cfg = W['abl']
        r = subprocess.run([sys.executable, cfg['script']], capture_output=True, text=True,
                           cwd=D4, env={**os.environ, **W['gate'], **cfg['env'], 'CKPT': conv})
        _ABL[conv] = r.stdout
    return _ABL[conv]


def printed_numbers():
    """Values the generated artefacts print, as numbers so provenance can be counted."""
    txt = [open(os.path.join(PROJ, W['table']), encoding='utf-8').read()]
    knife = []
    thresholds = set()
    for env in ({}, {'CKPT': 'final'}):
        r = subprocess.run([sys.executable, 'gate.py'], capture_output=True, text=True,
                           cwd=D4, env={**os.environ, **W['gate'], **env})
        txt.append(r.stdout)
        # The bootstrap-seed sensitivity digits a knife-edge sentence quotes exist only in
        # knife_edge.py's output; without this the auditor would reject its own generator.
        k = subprocess.run([sys.executable, 'knife_edge.py'], capture_output=True, text=True,
                           cwd=D4, env={**os.environ, **W['gate'], **env})
        knife.append(k.stdout)
        # `|lo| <= 0.002` is the tool's own window, not a measurement: a prose quote of a declared
        # threshold would otherwise be reported as a metric with unclear provenance, because the
        # digit happens to be one many real cells round to.
        thresholds |= {m.group(1) for m in THRESHOLD.finditer(k.stdout)}
    # Same reason for the fold cells: their digits live in the reporter's stdout, not the table.
    fold_out = fold_report()
    if fold_out:
        txt.append(fold_out)
    abl_out = '\n'.join(x for x in (abl_report('best'), abl_report('final')) if x)
    if abl_out:
        txt.append(abl_out)
    raw = set()
    for t in txt:
        raw |= {m.group(0) for m in re.finditer(r'(?<![\d.])0\.\d{2,4}(?![\d])', t)}
    kraw = set()
    for t in knife:
        kraw |= {m.group(0) for m in re.finditer(r'(?<![\d.])0\.\d{2,4}(?![\d])', t)}
    fraw = {m.group(0) for m in re.finditer(r'(?<![\d.])0\.\d{2,4}(?![\d])', fold_out or '')}
    araw = {m.group(0) for m in re.finditer(r'(?<![\d.])0\.\d{2,4}(?![\d])', abl_out)}
    allowed = set()
    for s in raw | kraw | fraw | araw:
        allowed |= variants(float(s))
    # The digit strings travel next to the floats: whether a value was printed as `0.858` or as
    # `0.8579` is the whole difference between a verbatim quote and a rounded one, and a float alone
    # cannot carry it.
    return allowed, {float(s) for s in (raw | kraw | fraw | araw)}, len(kraw), len(fraw), \
        len(araw), thresholds, raw | kraw | fraw | araw


def receipts():
    """Tags the ledgers print, expanded so one wave's spelling does not hide its receipts.

    m2 names the leg in the tag (`ckptfinal_<run>`); m3.sh writes a plain tag plus `ckpt=<c>` and
    names the sidecars in an `artefacts:` field. Reading only the tag form silently admitted 0 of
    the 16 rapeseed runs -- `arm-means 0`, no FLUX line -- so the auditor looked clean on the wave
    whose artefacts were being written under it. Same reasoning as gate.py's ART routing.
    """
    rec = set()
    done = 0
    for lg in W['logs']:
        for line in open(os.path.join(D4, 'logs', lg), encoding='utf-8'):
            m = re.search(r'\] DONE (\S+)(?:\s+ckpt=(\w+))?', line)
            if not m:
                continue
            done += 1
            rec.add(m.group(1))
            if m.group(2) == 'final':
                rec |= {f'ckptfinal_{m.group(1)}', f'srcfinal_{m.group(1)}'}
    return rec, done


def group_mean(run, conv, col):
    """Unweighted mean over test groups, recomputed from the per-image rows.

    The artefact's own `per_group[col]['mean']` is written rounded to 4 dp, so pooling three stored
    means gives 0.6788 where `gate.py`'s unrounded pooling gives 0.6787 -- one arm mean, two numbers,
    and a 3-dp prose quote with two sources. The auditor derives the statistic the generator prints.
    """
    sfx = '' if conv == 'best' else '.final'
    p = os.path.join(D4, 'runs', run, f'eval_test{sfx}_per_img.json')
    if not os.path.exists(p):
        return None
    gm = {}
    for r in json.load(open(p, encoding='utf-8')):
        if r.get(col) is not None:
            gm.setdefault(r['group'], []).append(r[col])
    if not gm:
        return None
    return sum(sum(v) / len(v) for v in gm.values()) / len(gm)


def derived(rec):
    """(arm means, allowed numbers, per-run best->final gains, values, hot files) from receipts only."""
    means, allowed, gains, nums, hot = {}, set(), [], set(), []
    now = time.time()
    for path in sorted(glob.glob(os.path.join(D4, 'runs', W['runs']))):
        run = os.path.basename(path)
        if not os.path.exists(os.path.join(path, 'config.json')):
            continue
        legs = {}
        for conv, fn, tag in (('best', 'eval_test.json', run),
                              ('final', 'eval_test.final.json', f'ckptfinal_{run}')):
            p = os.path.join(path, fn)
            if tag in rec and os.path.exists(p):
                legs[conv] = json.load(open(p))['per_group']
                age = now - os.path.getmtime(p)
                if age < 900:
                    hot.append(f'{os.path.basename(path)}/{fn} written {age / 60:.1f} min ago')
        for conv, pg in legs.items():
            for col in COLS:
                # coarsemix publishes main/lat keys as null: the head that would fill them is absent
                if pg.get(col, {}).get('mean') is not None:
                    allowed |= variants(pg[col]['mean'])
                    nums.add(pg[col]['mean'])
            m = GRID_RUN.match(run)
            if (m and m.group('arm') in ARMS and m.group('budget') in BUDGETS
                    and pg.get('coarse', {}).get('mean') is not None):
                v = group_mean(run, conv, 'coarse')
                if v is not None:
                    means.setdefault((m.group('arm'), conv, m.group('budget')), []).append(
                        (int(m.group('seed')), v))
        if len(legs) == 2:
            for col in COLS:
                a = legs['best'].get(col, {}).get('mean')
                b = legs['final'].get(col, {}).get('mean')
                if a is not None and b is not None:
                    allowed |= variants(abs(a - b))
                    nums.add(abs(a - b))
            gains.append(run)
            lp = os.path.join(path, 'log.jsonl')
            if os.path.exists(lp):
                arm = json.load(open(os.path.join(path, 'config.json'))).get('arm')
                col = 'val_coarse' if arm in ('coarsemix', 'srcpt_pretrain') else 'val_lat'
                rows = [json.loads(l) for l in open(lp, encoding='utf-8') if l.strip()]
                rows = [r for r in rows if r.get(col) is not None]
                if rows:
                    mx = max(r[col] for r in rows)
                    b = next(r for r in rows if r[col] == mx)
                    for k in ('val_coarse', 'val_main', 'val_lat'):
                        if b.get(k) is not None and rows[-1].get(k) is not None:
                            allowed |= variants(abs(b[k] - rows[-1][k]))
                            nums.add(abs(b[k] - rows[-1][k]))
        for fn, tag in (('eval_source.json', run), ('eval_source.final.json', f'srcfinal_{run}')):
            p = os.path.join(path, fn)
            if tag in rec and os.path.exists(p):
                r = json.load(open(p))['src_retention_val_fine_dice']
                for k in RET:
                    if r.get(k) is not None:
                        allowed |= variants(r[k])
                        nums.add(r[k])
    arm_means = {k: (len(v), sum(x for _, x in v) / len(v)) for k, v in means.items()}
    for n, v in arm_means.values():
        allowed |= variants(v)
        nums.add(v)
    # A pooled arm-mean over a *different* seed set is not a comparison: when one arm receipts a third
    # seed before its rival does, the two pooled means cover 3 and 2 seeds, and any ordering read off
    # them is confounded by which runs happened to finish.  Derive the shared-seed means for the pairs
    # the prose compares; they are quotable values, so they join `allowed` on the same footing.
    matched = {}
    for a, b in MATCH_PAIRS:
        for conv in ('best', 'final'):
            bs, na, nb, ra, rb = [], [], [], [], []
            for bg in BUDGETS:
                da = dict(means.get((a, conv, bg), ()))
                db = dict(means.get((b, conv, bg), ()))
                sh = sorted(set(da) & set(db))
                if not sh:
                    continue
                bs.append(bg)
                na.append(len(da))
                nb.append(len(db))
                ra.append((len(sh), sum(da[s] for s in sh) / len(sh)))
                rb.append((len(sh), sum(db[s] for s in sh) / len(sh)))
            if not bs:
                continue
            matched[(a, b, conv)] = (bs, ra, rb, na, nb)
            for _, v in ra + rb:
                allowed |= variants(v)
                nums.add(v)
    return arm_means, allowed, gains, nums, hot, matched


COLS6 = ('coarse', 'coarse', 'main', 'main', 'lat', 'lat')


def contrast_points():
    """name -> [(budget, seed, column, signed point estimate)] from the published paired-contrast tables.

    The pooled `allowed` set is sign-blind and arm-blind, so `+0.008` from one contrast passes for
    another -- a range copied off the wrong reference arm is precisely the v1 failure this exists to
    catch. `([+-]0\\.\\d{4})\\s*\\[` anchors on the estimate, never the CI bound that follows it, and
    the `### budget … — seed N` heading labels every row so prose can be narrowed to the budget it
    claims. The row label's arm class must admit underscores: `srcpt_finetune` is half of six
    published contrast names, and without it those rows never entered `contr`, so prose citing them
    could not be pinned to any arm at all.
    """
    out, sect, odd = {}, ('?', '?'), 0
    for line in open(os.path.join(PROJ, W['table']), encoding='utf-8').read().split('\n'):
        m = re.match(r'^### budget (g\d+).*seed (\d+)', line)
        if m:
            sect = (m.group(1), m.group(2))
            continue
        m = re.match(r'\|\s*`?([a-z][a-z0-9_]* (?:−|-) [a-z][a-z0-9_]*)`?\s*\|', line)
        if not m:
            continue
        vals = re.findall(r'([-+]0\.\d{4})\s*\[', line)
        if len(vals) != len(COLS6):
            odd += 1
        key = m.group(1).replace('-', '−')
        for col, v in zip(COLS6, vals):
            out.setdefault(key, []).append((sect[0], sect[1], col, float(v)))
    if odd:
        print(f'  note: {odd} contrast rows did not have 6 estimates (n/a heads), read as far as present')
    # Extend, never replace: a pair the table also publishes (`hiermix − coarsemix` exists in both)
    # must keep its g3 rows, or the fold wiring would silently delete the main grid's attribution.
    for k, v in fold_points().items():
        out.setdefault(k, []).extend(v)
    for k, v in abl_points().items():
        out.setdefault(k, []).extend(v)
    return out


FOLD_HDR = re.compile(r'^\s+([a-z][a-z0-9_]*) - ([a-z][a-z0-9_]*), per image\s*$')
FOLD_MM = re.compile(r'^\s+(coarse|main|lat)\s+mean ([-+]0\.\d{4}) median ([-+]0\.\d{4})')
FOLD_SUM = re.compile(r'^\s+([a-z][a-z0-9_]*) - ([a-z][a-z0-9_]*)\s+(coarse|main|lat):.*?'
                      r'mean-of-folds ([-+]0\.\d{4})\s*\(([^)]*)\)')


def fold_points():
    """[(budget, seed, col, value)] rows for the LOBO fold cells, keyed like the table's contrasts.

    The reporter prints three quotable forms per pair: the per-fold mean and median, and the
    cross-fold line's mean-of-folds plus each fold's own contribution.  All of them join the table's
    rows under the same `arm − arm` key, tagged budget `g2` (the fold arms' group budget -- the main
    grid is `g3`), so `check_ranges` still narrows by the budget a sentence names: a range quoted in
    a `g3` paragraph cannot be justified by a fold row and vice versa.
    """
    out = {}
    if not W.get('fold'):
        return out
    bg = W['fold']['budget']
    cur = None
    for line in fold_report().split('\n'):
        m = FOLD_HDR.match(line)
        if m:
            cur = f'{m.group(1)} − {m.group(2)}'
            continue
        m = FOLD_MM.match(line)
        if m and cur:
            out.setdefault(cur, []).append((bg, '0', m.group(1), float(m.group(2))))
            out.setdefault(cur, []).append((bg, '0', m.group(1), float(m.group(3))))
            continue
        m = FOLD_SUM.match(line)
        if m:
            key = f'{m.group(1)} − {m.group(2)}'
            vals = [float(m.group(4))] + [float(v) for v in re.findall(r'[-+]0\.\d{4}', m.group(5))]
            for v in vals:
                out.setdefault(key, []).append((bg, '0', m.group(3), v))
    if out:
        print(f'  note: {sum(len(v) for v in out.values())} fold rows (budget {bg}) merged into the '
              f'contrast pool from {W["fold"]["script"]}, for {len(out)} pair keys: '
              + ', '.join(sorted(out)))
    return out


ABL_FAM = re.compile(r'^-- ([A-Za-z][A-Za-z0-9]*) ')
ABL_RUN = re.compile(r'^\s+(\S+)\s+suffix\s+\S+\s+config\.seed\s+(\S+)\s+g(\d+)\s+ep\S+\s+'
                     r'eval-legs=\d+\s+ref=(\S+)\s*$')
ABL_CELL = re.compile(r'^\s+(coarse|main|lat)\s+([-+]0\.\d{4})\s*\[([-+]0\.\d{4}),'
                      r'([-+]0\.\d{4})\]\s+(WIN|ns|LOSE)\*?\s+n(\d+)')


def _abl_arm(rn):
    """arm family of a run name, read through the same prefix the wave is audited by."""
    m = re.match(rf'^{re.escape(W["prefix"])}(.+)_g\d+_(s\S*)$', rn)
    return m.group(1) if m else None


def abl_points():
    """[(budget, seed, col, value)] rows for the wheat ablation cells, keyed like the contrasts.

    The published tables carry only the six core arms, so an ablation delta has no table row and
    `fold_points`'s reasoning applies unchanged: the reporter is the canonical artefact, and without
    its rows here every ablation range would be RANGE-MISATTRIBUTED (or, if the pooled set were
    widened instead, pinned to an arm the paragraph never names).  Rows keep the budget and the
    recorded `config.seed` the reporter read, so a sentence that says "g40, seed 0" narrows to the
    cells actually priced at that pair -- and the five `_s1` directories whose record says seed 0 are
    tagged 0, not 1, because the record is what the run trained with.
    """
    out = {}
    if not W.get('abl'):
        return out
    fam, cur = None, None
    for line in abl_report('best').split('\n'):
        m = ABL_FAM.match(line)
        if m:
            fam = m.group(1)
            continue
        m = ABL_RUN.match(line)
        if m:
            rn, seed, ng, rb = m.group(1), m.group(2), m.group(3), m.group(4)
            if not seed.isdigit():
                cur = None
                print(f'  note: {rn} has no recorded config.seed ({seed!r}), so none of its cells '
                      f'enter the range pool')
                continue
            ref = _abl_arm(rb)
            if not (fam and ref):
                cur = None
                print(f'  note: could not name the pair for {rn} (family {fam!r} vs reference '
                      f'{rb!r}), so its cells are unpinned')
                continue
            cur = (f'{fam} − {ref}', f'g{ng}', seed)
            continue
        m = ABL_CELL.match(line)
        if m and cur:
            out.setdefault(cur[0], []).append((cur[1], cur[2], m.group(1), float(m.group(2))))
    if out:
        print(f'  note: {sum(len(v) for v in out.values())} ablation rows merged into the contrast '
              f'pool from {W["abl"]["script"]}, for {len(out)} pair keys: ' + ', '.join(sorted(out)))
    return out


# The arm names carry underscores (`srcpt_finetune`), and a class without them silently truncated
# every such name to its last segment — the contrast then matched no table key, so its range was
# either reported as belonging to some other arm in the same paragraph or left unpinned.  Upper case
# belongs in the class too: three ablation families are spelled `abNoReplay` / `abNohier` /
# `hiermixD`, and a lowercase-only class truncated each to its leading `ab`/`hiermix`, so a range
# quoted beside one of those names could never be attributed to it.
NAME = re.compile(r'([a-zA-Z][a-zA-Z0-9_]*)\s*[-−]\s*([a-zA-Z][a-zA-Z0-9_]*)')
SPAN = re.compile(r'([-+−]?0\.\d{2,4})\s*(?:…|\.\.\.|–|—)\s*([-+−]?0\.\d{2,4})')


def matches(rows, q, dp):
    """A signed quote must equal a signed table value; an unsigned one a magnitude."""
    q = q.replace('−', '-')
    signed = {f'%+.{dp}f' % v for _, _, _, v in rows}
    absp = {f'%.{dp}f' % abs(v) for _, _, _, v in rows}
    return (q in signed) if q[0] in '+-' else (q in absp)


EPOCH = re.compile(r'(\d{2,3})\s*[-\s ]?\s*epoch')
REFARM = {'100': 'fullref', '200': 'fullref200'}


def block_names(text, contr):
    """(names written out, names the block could be citing) for one paragraph.

    Prose alternates between `hiermix − fullref200` and "the 100-epoch reference" inside a single
    block, so a range owned by the second reference is legitimate there. An epoch phrase therefore
    admits the same subject arms against that reference. Only written names count for attribution;
    a block with none is unpinned, because guessing an owner from "the 200-epoch one" alone would
    invent the very pairing this check is meant to verify.
    """
    named = sorted({f'{a} − {b}' for a, b in NAME.findall(text)} & set(contr))
    firsts = {n.split(' − ')[0] for n in named}
    want = {REFARM[m] for m in EPOCH.findall(text) if m in REFARM}
    extra = {k for k in contr if want and k.split(' − ')[1] in want and k.split(' − ')[0] in firsts}
    return named, sorted(set(named) | extra)


def check_ranges(paras, contr, bad):
    """Pin every `X…Y` Dice range to a contrast its own paragraph can cite.

    The paragraph -- not the line -- is where these manuscripts put the attribution (a bullet labels
    the contrast on one line and quotes the range on the next). One candidate: both endpoints must be
    that contrast's numbers, narrowed to the budgets/seeds the span's own line names, since a range
    copied off the wrong reference arm is the v1 failure this exists to catch. Several candidates:
    the range must belong to at least one of them -- weaker than pairing them in range order, which
    the prose does not mark, but a range copied from an uncited arm still fails.
    """
    pinned = unpinned = 0
    for f, start, lines in paras:
        text = '\n'.join(t for _, t in lines).replace('`', '')
        named, cands = block_names(text, contr)
        spans = [(i, lo, hi) for i, raw in lines for lo, hi in SPAN.findall(raw.replace('`', ''))]
        if not named:
            if SPAN.findall(text):
                unpinned += len(SPAN.findall(text))
                print(f'  unpinned {f}:{start}  ' + '; '.join(
                    f'{a}…{b}' for a, b in SPAN.findall(text)))
            continue
        for i, lo, hi in spans:
            pinned += 1
            raw = dict(lines)[i]
            bud = set(re.findall(r'\bg\d+\b', raw))
            sd = set(re.findall(r'seed\s*(\d)', raw))
            dp = max(len(lo.split('.')[1]), len(hi.split('.')[1]))
            hits, near = [], []
            for key in cands:
                rows = [(b, s, c, v) for b, s, c, v in contr[key]
                        if (not bud or b in bud) and (not sd or s in sd)] or contr[key]
                if matches(rows, lo, dp) and matches(rows, hi, dp):
                    hits.append(key)
                elif matches(contr[key], lo, dp) and matches(contr[key], hi, dp):
                    near.append(key)
            if not hits:
                scope = f'budget {sorted(bud)}' if bud else 'any budget'
                scope += f', seed {sorted(sd)}' if sd else ''
                why = (f'exists for {" / ".join(near)} but outside {scope}' if near
                       else f'belongs to no citable contrast (their span is '
                            f'{min([v for k in cands for _, _, _, v in contr[k]]):+.4f}…'
                            f'{max([v for k in cands for _, _, _, v in contr[k]]):+.4f})')
                bad.append((f, i, f'{lo}…{hi}', f'RANGE-MISATTRIBUTED to {" / ".join(cands)}: '
                                     f'{why} | ' + raw.strip()[:60]))
    return pinned, unpinned


ITEM = re.compile(r'(?:^\s*)(?:\d+\.|[*+-])\s')


def paragraphs():
    """Manuscript text in claim-sized blocks, as (file, first line number, [(lineno, text)]).

    A blank line splits blocks, and so does a list-item marker: the manuscripts state one claim per
    bullet, and a blank line alone would glue every item of a numbered list into one paragraph --
    letting the contrast named in item 3 veto a range quoted in item 2. A bullet's own label and its
    range sit on different lines, which is why the block -- not the line -- carries the attribution.
    A standalone `<!--WAVE:x-->` tag also splits, for the same reason read the other way: attribution
    is taken from the block's first line, so a bullet whose registered hypothesis (wheat) runs on
    without a blank line into its own appended outcome (tomato) would be audited wholly as wheat, and
    a correctly scoped tomato range would fail the wheat audit.
    """
    out = []
    for f in MS:
        block, top = [], 0
        for i, line in enumerate(ms_lines(f) + [''], 1):
            if line.strip().startswith('<!--') and WAVE_MARK.search(line):
                if block:
                    out.append((f, top, block))
                    block = []
                continue
            if line.strip() and not ITEM.match(line):
                if not block:
                    top = i
                block.append((i, line))
            elif line.strip():
                if block:
                    out.append((f, top, block))
                block, top = [(i, line)], i
            elif block:
                out.append((f, top, block))
                block = []
    # Every block is scoped by the wave tag its first line carries, however it was terminated.
    # Filtering only the blank-line branch let an unmarked (wheat) intro block into the tomato
    # audit, and a list-item-terminated block escaped scoping altogether.
    return [b for b in out if WLINE[b[0]].get(b[1]) == WAVE]


def main():
    rec, n_done = receipts()
    allowed, printed, n_knife, n_fold, n_abl, thresholds, printed_str = printed_numbers()
    arm_means, extra, gains, dn, hot, matched = derived(rec)
    allowed |= extra
    sources = printed | dn
    # A source's identity is the digit string it is printed with: 0.6788 and the artefact's
    # 0.6787667 are one number at the published precision, and counting them as two "sources" turns
    # every honest quote into a finding while a genuinely different pair stays hidden.
    # The same rule cuts the other way: padding a `0.858` print up to `0.8580` manufactures a second
    # 4-dp source for a quantity the artefacts print at 3 dp, so a verbatim quote of that print gets
    # reported as unclear provenance beside the derived 0.8579. Only a string that really carries four
    # decimals is a 4-dp source; a derived full-precision value is rendered at four because that is
    # the precision a quote would have to match.
    exact4 = ({f'{v:.4f}' for v in dn}
              | {s for s in printed_str if len(s) - s.index('.') - 1 >= 4})
    bad, ambiguous = [], []
    n_scope = n_thr = 0
    for f in MS:
        for i, line in enumerate(ms_lines(f), 1):
            if WLINE[f].get(i) != WAVE:
                continue
            for m in re.finditer(r'(?<![\d.])0\.\d{3,4}(?![\d])', line):
                q = m.group(0)
                n_scope += 1
                if q not in allowed:
                    bad.append((f, i, q, line.strip()[:90]))
                elif len(q) == 6:
                    # a 4-dp quote should be printed verbatim, not arrive by rounding
                    if q not in exact4:
                        bad.append((f, i, q, 'rounded, never printed | ' + line.strip()[:70]))
                elif q in thresholds:
                    n_thr += 1
                else:
                    cand = {s for s in exact4 if f'{float(s):.3f}' == q}
                    if len(cand) > 1:
                        ambiguous.append((f, i, q, sorted(cand)))
    print(f'WAVE {WAVE}: {n_done} DONE lines -> {len(rec)} admitted tags   '
          f'source values {len(sources)}   arm-means {len(arm_means)}   '
          f'both-leg runs {len(gains)}   allowed after rounding {len(allowed)}')
    # knife_edge.py is what makes a bootstrap-seed sentence auditable; a zero here means its
    # sweep values were silently absent from the allowed pool.
    print(f'   bootstrap-seed values pinned by knife_edge.py: {n_knife}'
          + ('' if n_knife else '   <-- UNDECIDED: knife_edge printed no sweep values'))
    # Same rule for the fold pool: a wave wired to a reporter that prints nothing would otherwise
    # look audited while every fold quote was matched by an unrelated table cell.
    if W.get('fold'):
        print(f'   fold values pinned by {W["fold"]["script"]}: {n_fold}'
              + ('' if n_fold else '   <-- UNDECIDED: no fold cell is receipted yet, so a fold '
                                   'quote has no source of its own'))
    # Same rule a third time: the ablation arms reach this auditor only through their own reporter,
    # so an empty pool there means the appendix is unchecked rather than correct.
    if W.get('abl'):
        print(f'   ablation values pinned by {W["abl"]["script"]}: {n_abl}'
              + ('' if n_abl else '   <-- UNDECIDED: the ablation reporter printed no receipted cell, '
                                  'so an ablation quote has no source of its own'))
    # A wave with no in-scope prose would otherwise exit 0 having compared nothing.
    print(f'   quotes in scope for WAVE={WAVE}: {n_scope}'
          + ('   <-- UNDECIDED: no prose carries this wave marker, so nothing was audited'
             if not n_scope else ''))
    if hot:
        print('FLUX: scored artefacts written inside the last 15 min, so this table was read off a '
              'moving tree and an arm-mean can sit at n-1 -- re-read once the queue is idle: '
              + '; '.join(hot[:6]))
    print('\nRANGE ATTRIBUTION (every `X…Y` quote tied back to a paired-contrast row):')
    npin, nunpin = check_ranges(paragraphs(), contrast_points(), bad)
    print(f'  {npin} ranges pinned to a named contrast, {nunpin} printed above for manual reading')
    print('\nARM MEANS (coarse; unweighted mean over test groups recomputed from the per-image rows, '
          'which is the statistic gate.py prints -- receipted seeds only, quote with n):')
    rows = {}
    for arm in ARMS:
        for conv in ('best', 'final'):
            seq = [arm_means[(arm, conv, b)] for b in BUDGETS if (arm, conv, b) in arm_means]
            if seq:
                rows[(arm, conv)] = seq
                print(f'  {arm:<15}{conv:<6}' + '  '.join(
                    f'{b} n{n}={v:.4f}' for b, (n, v) in zip(BUDGETS, seq)))
    # Seed-matched rows join the series check: a prose series may legitimately be the shared-seed mean
    # of a pair, and rejecting it would push the writer back onto the confounded pooled comparison.
    if matched:
        print('\nARM MEANS, SEED-MATCHED (only seeds receipted in both arms of the pair):')
    for (a, b, conv), (bs, ra, rb, na, nb) in matched.items():
        rows[(f'{a}~{b}', conv, a)] = ra
        rows[(f'{a}~{b}', conv, b)] = rb
        print(f'  {a} vs {b} [{conv}] shared seeds n={[n for n, _ in ra]} '
              f'(pooled n: {a}={na}, {b}={nb})  ' + '  '.join(
                  f'{bg} {x:.4f}/{y:.4f}' for bg, (_, x), (_, y) in zip(bs, ra, rb)))
    # A pooled "allowed" set cannot see an arm-mean that moved when a new seed receipted: the old
    # value is still a per-run cell somewhere, so it stays legal. A quoted *series* is identified by
    # its neighbours, so all-but-one agreement pins it to one row and exposes the stale position.
    print('\nARM-SERIES CHECK (slash series of >=3 quoted 3-dp values vs the rows above):')
    nmatch = nmis = nunk = 0
    for f in MS:
        for i, line in enumerate(ms_lines(f), 1):
            if WLINE[f].get(i) != WAVE:
                continue
            for m in re.finditer(r'(?<![\d.])0\.\d{3}(?:\s*/\s*0\.\d{3}){2,}', line):
                ser = [float(x) for x in re.findall(r'0\.\d{3}', m.group(0))]
                best = 0
                for key, seq in rows.items():
                    s3 = [f'{v:.3f}' for _, v in seq]
                    for st in range(0, len(s3) - len(ser) + 1):
                        win = s3[st:st + len(ser)]
                        ok = sum(1 for a, b in zip(win, ser) if a == f'{b:.3f}')
                        if ok == len(ser):
                            best = -1
                            break
                        best = max(best, ok)
                    if best == -1:
                        break
                if best == -1:
                    nmatch += 1
                elif best == len(ser) - 1:
                    nmis += 1
                    print(f'  MISMATCH  {f}:{i}  {m.group(0)}  '
                          f'(only {best} of {len(ser)} positions agree with any arm-mean row)')
                else:
                    nunk += 1
                    print(f'  review    {f}:{i}  {m.group(0)}  (matches <= {best} positions)')
    print(f'  {nmatch} series match an arm-mean row, {nmis} mismatched, {nunk} unmatched')
    print(f'\nUNMATCHED QUOTES: {len(bad)}')
    for f, i, num, ctx in bad:
        print(f'  {f}:{i}  {num}   {ctx}')
    print(f'\n3-dp QUOTES WITH MORE THAN ONE SOURCE VALUE (right number, unclear provenance): {len(ambiguous)}')
    for f, i, num, cand in ambiguous:
        print(f'  {f}:{i}  {num}  <-  ' + ', '.join(cand[:6]))
    # The exemption is a silence, so it is printed: a threshold quoted in prose is the only class of
    # digit this script refuses to attribute, and a reader must be able to see that it is one digit.
    print(f'\ndeclared thresholds quoted and exempt from attribution: {n_thr} '
          + (f'({", ".join(sorted(thresholds))})' if thresholds else '(none in this wave)'))
    if bad or nmis or not n_scope:
        sys.exit(1)


if __name__ == '__main__':
    main()
