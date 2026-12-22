#!/usr/bin/env python
"""Qualitative mask panels: selection and rendering are CPU, only the mask dump needs a lane.

  TARGET=wheat .../python quali.py --select    # fix runs + example stems + crop windows
  .../python dump_masks.py --spec logsnaps/quali_wheat.json --device cuda:N
  TARGET=wheat .../python quali.py --render    # draw from the dumped crops

Two rules make the panel quotable. (1) The runs come from gate's own admission tests, so an
unreceipted or copy-of-best artefact cannot put a mask on the figure. (2) The example is chosen by
a rule fixed here -- lowest budget tier of that target's grid, one seed, the quantiles of the
reference arm's *per-image* lateral Dice -- so no example is picked by looking at its mask.
"""
import json
import os
import re
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TARGET = os.environ.get('TARGET', 'wheat')
CKPT = 'final'            # the only convention every target is receipted under
SEED = int(os.environ.get('QSEED', '0'))
ARMS = ['fullref', 'hiermix', 'srcpt_finetune', 'scratch']
QUANTS = [0.15, 0.50, 0.85]
LATVOL_KEYS = ('n_lat', 'px_lat')
WIN = int(os.environ.get('WIN', '480'))
MIN_LAT = 25              # a window aimed at <25 lateral pixels is an empty example
SPEC = f'{HERE}/logsnaps/quali_{TARGET}.json'
MASKS = f'{HERE}/logsnaps/quali_{TARGET}_masks.npz'
OUTDIR = os.environ.get('FIGDIR') or f'{HERE}/figures/{TARGET}'


def img_rows(g, rn):
    """Per-image rows, admitted by the same two tests gate.gvals applies (receipt + honest ckpt)."""
    p = f'{g.RUNS}/{rn}/eval_test{g.SFX}_per_img.json'
    if not os.path.exists(p):
        return None, 'artefact absent'
    if not g.quotable(rn, g.SFX, 'test'):
        return None, 'no DONE receipt for this convention'
    if g.SFX:
        h = f'{g.RUNS}/{rn}/eval_test{g.SFX}.json'
        if not os.path.exists(h) or json.load(open(h)).get('ckpt') != 'final':
            return None, 'endpoint file is not a proven final re-score'
    return json.load(open(p)), ''


def select():
    import figures as F
    import train as T
    pt, g = F.load(TARGET, CKPT)
    ng = min(pt.BUDGETS)
    runs, dropped = {}, []
    for a in ARMS:
        rn = g.run(a, ng, SEED)
        rr, why = img_rows(g, rn)
        if rr is None:
            dropped.append(f'{a}@{rn}: {why}')
            continue
        runs[a] = (rn, {r['stem']: r for r in rr if r.get('lat') is not None})
    if len(runs) < 2:
        sys.exit(f'only {len(runs)} panel arm(s) admitted at ckpt={CKPT}: {dropped}')
    common = set.intersection(*[set(v) for v in (r[1] for r in runs.values())])
    gmap = {}
    for a, (rn, rr) in runs.items():
        for s in common:
            gmap.setdefault(s, set()).add(rr[s]['group'])
    mixed = [s for s in common if len(gmap[s]) > 1]
    assert not mixed, f'{mixed[0]} is filed under >1 group across panel arms: {gmap[mixed[0]]}'
    n_null = sum(len(runs[a][1]) for a in runs) - len(runs) * len(common)
    # Stratify on the ground-truth label volume, never on a model output: the same three examples
    # then hold for every arm, so no arm gets its good cases. The field name differs by target
    # (wheat/rapeseed carry branch counts, tomato pixel counts), so it is resolved and printed.
    man = json.load(open(f'{HERE}/{TARGET}/manifest.json'))
    fld = next((k for k in LATVOL_KEYS if k in man[0]), None)
    if fld is None:
        sys.exit(f'no lateral-volume field {LATVOL_KEYS} in {TARGET}/manifest.json')
    vol = {r['stem']: r[fld] for r in man}
    unvol = [s for s in common if not vol.get(s)]
    order = sorted(common, key=lambda s: (vol.get(s, 0), s))
    picks, seen = [], set()
    for q in QUANTS:
        st = order[min(len(order) - 1, int(round(q * (len(order) - 1))))]
        if st not in seen:
            seen.add(st)
            picks.append(st)

    T.set_target(TARGET)
    T.set_splits('')
    _, _, tgt_test, _ = T.load_target_records(TARGET)
    rec = {r['stem']: r for r in tgt_test}
    windows = []
    for st in picks:
        lb = np.asarray(Image.open(rec[st]['lab']))
        if lb.ndim == 3:
            lb = lb[..., 0]
        lb = lb.astype(np.uint8)
        H, W = lb.shape
        ys, xs = np.nonzero(lb == 2)
        if len(ys) < MIN_LAT:
            ys, xs = np.nonzero(T.root_mask(lb))
        if not len(ys):
            print(f'  skip {st}: label has no root pixel at all')
            continue
        win = min(WIN, H, W)
        oy = int(np.clip(round(float(np.median(ys))) - win // 2, 0, H - win))
        ox = int(np.clip(round(float(np.median(xs))) - win // 2, 0, W - win))
        inwin = int((lb[oy:oy + win, ox:ox + win] == 2).sum())
        windows.append({'stem': st, 'group': rec[st]['group'], 'origin': [oy, ox], 'win': win,
                        'lat_volume': vol.get(st), 'lat_px_full': int(len(ys)),
                        'lat_px_win': inwin,
                        'main_px_win': int((lb[oy:oy + win, ox:ox + win] == 1).sum()),
                        'image_size': [int(H), int(W)],
                        'dice': {a: {k: runs[a][1][st].get(k) for k in ('coarse', 'main', 'lat')}
                                 for a in runs}})
    if not windows:
        sys.exit(f'no usable example window for TARGET={TARGET} over {len(common)} common stems')
    spec = {'target': TARGET, 'ckpt': CKPT, 'seed': SEED, 'budget_group': ng,
            'budget_pct': round(ng / pt.POOL * 100, 1), 'stratify_field': fld,
            'volume_range': [min(vol.get(s, 0) for s in common),
                             max(vol.get(s, 0) for s in common)],
            'rule': (f'lowest budget tier g{ng}, seed {SEED}, ckpt {CKPT}.pt; examples = quantiles '
                     f'{QUANTS} of the ground-truth lateral-root volume ("{fld}") over the stems '
                     f'every panel arm scored, so the same examples hold for all arms; window = '
                     f'{WIN}px centred on the median lateral-root pixel of the ground truth'),
            'arms': {a: runs[a][0] for a in runs},
            'dropped_arms': dropped,
            'n_common_stems': len(common),
            'n_stems_zero_lat': unvol,
            'n_common_groups': len({next(iter(v)) for v in gmap.values()}),
            'n_stems_scored': {a: len(runs[a][1]) for a in runs},
            'n_rows_without_lat': n_null,
            'picks': windows}
    os.makedirs(os.path.dirname(SPEC), exist_ok=True)
    json.dump(spec, open(SPEC, 'w'), indent=1)
    print(f'{TARGET}: ckpt={CKPT} budget=g{ng} ({spec["budget_pct"]}% of {pt.POOL} '
          f'{pt.UNIT_WORD}s) seed={SEED}')
    print(f'  arms admitted {len(runs)}/{len(ARMS)}: ' + ', '.join(f'{a}={runs[a][0]}' for a in runs))
    for d in dropped:
        print(f'  dropped arm: {d}')
    print(f'  stems scored per arm: ' + ', '.join(f'{a}={len(runs[a][1])}' for a in runs)
          + f' -> common {len(common)} across {spec["n_common_groups"]} test '
            f'{pt.UNIT_WORD}s (rows with lat=None excluded; per-arm deficits '
            f'{", ".join(f"{a}={len(runs[a][1]) - len(common)}" for a in runs)})')
    print(f'  stratified on ground-truth "{fld}" over the common stems: '
          f'range {spec["volume_range"][0]}-{spec["volume_range"][1]}, quantiles {QUANTS}')
    for w in windows:
        print(f'  pick {w["stem"]}  group={w["group"]}  {fld}={w["lat_volume"]}  '
              f'win={w["win"]}@{w["origin"]}  lat px in window {w["lat_px_win"]}/{w["lat_px_full"]} '
              f'(main {w["main_px_win"]})  '
              + ' '.join(f'{a}:{w["dice"][a]["lat"]:.3f}' for a in runs))
    print(f'  wrote {SPEC}')


def arm_tier(rn, spec):
    """An arm's own label budget, read off its run name.

    Needed because the panel rows are not same-budget: the fully-annotated reference is a b1.0
    run while the low-resource arms are g<ng>, and a reader must see that from the row label.
    A g-tier other than the panel's own prints '?' rather than a number derived from a pool
    size this half of the code does not load."""
    m = re.search(r'_(?:b(\d+(?:\.\d+)?)|g(\d+))_s\d+$', rn)
    if not m:
        return '?'
    if m.group(1):
        return f'{float(m.group(1)) * 100:.0f}%'
    return f'{spec["budget_pct"]}%' if int(m.group(2)) == spec['budget_group'] else '?'


def render():
    import dump_masks as D
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if not os.path.exists(MASKS):
        sys.exit(f'{MASKS} missing -- run dump_masks.py first (needs a free lane)')
    spec = json.load(open(SPEC))
    art = np.load(MASKS)
    arms = list(spec['arms'])
    cols = [p['stem'] for p in spec['picks']]
    need = ['rgb/' + s for s in cols] + [f'{a}/' + s for a in arms for s in cols] \
        + ['gt/' + s for s in cols]
    missing = [k for k in need if k not in art.files]
    print(f'{TARGET}: spec arms={len(arms)} examples={len(cols)} '
          f'cells required={len(need)} present={len(need) - len(missing)}')
    if missing:
        sys.exit(f'{len(missing)} mask cell(s) not dumped yet: {missing[:6]}')
    rows = ['gt'] + arms
    for a in arms:
        if f'{a}/dice' not in art.files:
            sys.exit(f'{MASKS} predates the two-scope lat badges ({a}/dice missing) '
                     f'-- re-run dump_masks.py on a free lane')
    checked, worst = 0, (0.0, '', '')
    labels = {'gt': 'ground truth'}
    labels.update({a: f'{a}\n{arm_tier(spec["arms"][a], spec)} labels' for a in arms})
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.5 * len(cols), 2.1 * len(rows)))
    axes = np.atleast_2d(axes)
    for j, st in enumerate(cols):
        w = next(p for p in spec['picks'] if p['stem'] == st)
        rgb = art['rgb/' + st]
        axes[0][j].set_title(f'{w["group"]}\n{spec["stratify_field"]}={w["lat_volume"]}\n'
                             f'{w["lat_px_win"]} of {w["lat_px_full"]} lat px shown', fontsize=6.5)
        for i, r in enumerate(rows):
            ax = axes[i][j]
            ax.imshow(rgb, cmap='gray', vmin=np.percentile(rgb, 2), vmax=np.percentile(rgb, 99.5))
            m = art['gt/' + st] if r == 'gt' else art[f'{r}/{st}']
            if (m == 1).any():
                ax.contour(m == 1, levels=[.5], colors='#2e9e5b', linewidths=.7)
            if (m == 2).any():
                ax.contour(m == 2, levels=[.5], colors='#d02020', linewidths=.9)
            if r != 'gt':
                img_d, crop_d, pub = (None if v < 0 else float(v)
                                      for v in art[f'{r}/dice'][j])
                if pub is not None and img_d is not None:
                    checked += 1
                    if abs(img_d - pub) > worst[0]:
                        worst = (abs(img_d - pub), r, st)
                    if abs(img_d - pub) > D.LAT_TOL:
                        sys.exit(f'{r}/{st}: badge whole-image lat {img_d:.4f} != artefact '
                                 f'{pub:.4f} -- the archive is not the scored prediction '
                                 f'(tolerance dump_masks.LAT_TOL={D.LAT_TOL:g})')
                txt = ('lat --' if crop_d is None else f'lat {crop_d:.3f} in crop')
                if img_d is not None:
                    txt += f'\n{img_d:.3f} whole image'
                ax.text(.98, .03, txt, transform=ax.transAxes, fontsize=6,
                        ha='right', va='bottom', color='white', linespacing=1.15,
                        bbox=dict(fc='black', ec='none', alpha=.55, pad=1.2))
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(labels[r], fontsize=8, rotation=0, ha='right', va='center',
                              labelpad=34)
    handles = [Line2D([0], [0], color='#2e9e5b', lw=1.1), Line2D([0], [0], color='#d02020', lw=1.1)]
    fig.legend(handles, ['main-line boundary', 'lateral-root boundary'], loc='lower center',
               ncol=2, fontsize=7, frameon=False)
    fig.suptitle(f'{spec["target"]}: same crops, same checkpoint convention '
                 f'({spec["ckpt"]}.pt), g{spec["budget_group"]} '
                 f'({spec["budget_pct"]}% of labels), seed {spec["seed"]}', fontsize=9)
    os.makedirs(OUTDIR, exist_ok=True)
    out = f'{OUTDIR}/f5_qualitative_{spec["ckpt"]}'
    assert len(arms) >= 2 and len(cols) >= 1, 'panel has nothing to contrast'
    fig.tight_layout(rect=(0, .03, 1, .95))
    fig.savefig(out + '.pdf', bbox_inches='tight')
    fig.savefig(out + '.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'  badges: {checked} of {len(arms) * len(cols)} arm cells had their whole-image lat '
          f'Dice re-derived from the dumped masks and compared with the scored artefact; '
          f'largest gap {worst[0]:.6f}'
          + (f' ({worst[1]}/{worst[2]})' if worst[1] else ''))
    cap = '\n'.join([
        f'Figure: {spec["target"]} qualitative lateral-root masks, checkpoint {spec["ckpt"]}.pt.',
        f'Rule (fixed before any mask was seen): {spec["rule"]}',
        'Runs (all receipted for this convention): '
        + ', '.join(f'{a}={spec["arms"][a]}' for a in spec['arms']),
        'Rows are not label-matched: each row label carries that arm\'s own label budget read '
        'from its run name, so the fully-annotated reference row is an upper reference, not a '
        'same-budget control.',
        'Each cell carries two lateral Dice values: the upper is recomputed inside the drawn '
        'window (what the contours show), the lower is the whole-image score the results table '
        'publishes. They differ whenever the window excludes ground-truth or predicted lateral '
        'pixels, so only the upper number is checkable from the drawing.',
        'Dropped arms: ' + ('; '.join(spec['dropped_arms']) if spec['dropped_arms'] else 'none'),
        'Column headers give the stem\'s group, its ground-truth lateral quantity (the field the '
        'examples were stratified on), and how many of the whole image\'s lateral pixels fall '
        'inside the drawn window.',
        f'Coverage: {spec["n_common_stems"]} stems common to all panel arms across '
        f'{spec["n_common_groups"]} test units. The whole-image badge is the value read from that '
        f'run\'s own eval_test{".final" if spec["ckpt"] == "final" else ""}_per_img.json '
        f'artefact; the in-crop badge is recomputed from the dumped mask with train.py\'s own '
        f'dice_n. dump_masks.py re-derives the whole-image number from the same checkpoint and '
        f'refuses to write the archive unless it still equals the artefact, so the contours and '
        f'the published cell cannot disagree silently.'])
    open(out + '.caption.txt', 'w').write(cap + '\n')
    print(f'  wrote {out}.{{pdf,png,caption.txt}}  ({len(rows)}x{len(cols)} cells, '
          f'{len(rows) * len(cols)} drawn)')


if __name__ == '__main__':
    if '--render' in sys.argv:
        render()
    elif '--select' in sys.argv:
        select()
    else:
        sys.exit('usage: quali.py --select | --render   (scope with TARGET=)')
