#!/usr/bin/env python
"""GPU: dump the mask crops named by a quali.py --select spec, using the scored arm's own rule.

Nothing here chooses an example: the stems, crop origins and sizes come from the spec, which was
written before any mask existed. Each run is re-checked against gate's admission tests (receipt +
honest ckpt field) so a spec left behind by a drained wave cannot be rendered from unreceipted
weights, and the checkpoint epoch is recorded next to the mask.

Usage (free lane only; refuses unless >=7 GiB is idle on the device):
  python dump_masks.py --spec logsnaps/quali_wheat.json --device cuda:0
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MIN_FREE_GIB = 7.0
# Largest tolerated |re-inferred whole-image lat Dice - scored artefact|. The scored artefacts
# round to 4 dp, so anything above this is a different prediction, not a rounding artefact.
LAT_TOL = 2e-4


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    target, ckpt = spec['target'], spec['ckpt']

    free, total = torch.cuda.mem_get_info(a.device)
    print(f'{a.device}: free {free / 2**30:.1f} GiB of {total / 2**30:.1f} GiB', flush=True)
    if free / 2**30 < MIN_FREE_GIB and not os.environ.get('FORCE'):
        sys.exit(f'refusing to co-load onto a busy lane (free {free / 2**30:.1f} GiB < '
                 f'{MIN_FREE_GIB}); wait for worker idle-exit, or set FORCE=1 deliberately')

    import figures as F
    import train as T
    pt, g = F.load(target, ckpt)
    runs = spec['arms']
    for arm, rn in runs.items():
        if not g.quotable(rn, g.SFX, 'test'):
            sys.exit(f'{rn} ({arm}) is no longer quotable at ckpt={ckpt}; spec is stale')

    T.set_target(target)
    T.set_splits('')
    _, _, tgt_test, _ = T.load_target_records(target)
    rec = {r['stem']: r for r in tgt_test}
    picks = spec['picks']
    store = T.RAMStore([rec[p['stem']] for p in picks], 'quali')
    out = {}
    for p in picks:
        st = p['stem']
        raw = np.asarray(Image.open(rec[st]['img']))
        y0, x0 = p['origin']
        w = p['win']
        out['rgb/' + st] = raw[y0:y0 + w, x0:x0 + w]
        lb = np.asarray(Image.open(rec[st]['lab']))
        lb = (lb[..., 0] if lb.ndim == 3 else lb).astype(np.uint8)
        assert lb.shape[0] >= y0 + w and lb.shape[1] >= x0 + w, \
            f'{st}: spec crop {p["origin"]}+{w} overruns label {lb.shape}'
        out['gt/' + st] = lb[y0:y0 + w, x0:x0 + w]
        assert int((out['gt/' + st] == 2).sum()) == p['lat_px_win'], \
            f'{st}: dumped lateral pixel count != the count the spec recorded'

    gaps, bad = [], []
    for arm, rn in runs.items():
        cfg = json.load(open(f'{g.RUNS}/{rn}/config.json'))
        T.set_target(cfg.get('target', target))
        T.set_splits(cfg.get('splits_key', ''))
        p = f'{g.RUNS}/{rn}/{ckpt}.pt'
        if not os.path.exists(p):
            sys.exit(f'{rn}: {p} missing, so the {ckpt}.pt panel cannot be produced')
        ck = torch.load(p, map_location=a.device)
        model = T.Net().to(a.device)
        T.load_compat(model, ck['model'])
        model.eval()
        drows = {}
        print(f'{arm} <- {rn} (arm_of_run={cfg["arm"]}, ckpt ep={ck.get("ep")})', flush=True)
        for i, pl in enumerate(picks):
            st = pl['stem']
            im, mu, sd, lb8 = store.get(rec[st])[:4]
            fine, coarse, src7 = T.predict_full(model, im, a.device, (mu, sd))
            # the same head-selection rule the published cell for this arm was scored with
            if cfg['arm'] == 'srcpt_pretrain':
                fg = src7.argmax(0)
            elif cfg['arm'] == 'coarsemix':
                fg = None
            else:
                fg = fine.argmax(0)
            if fg is None:
                print(f'  {arm}/{st}: arm has no fine head, lateral mask undefined -> skipped')
                continue
            y0, x0 = pl['origin']
            w = pl['win']
            fgn = fg.numpy()
            gt8 = lb8.astype(np.int64)
            # The published cell scores lat on the WHOLE image (train.py's dz(fg==2, gt==2));
            # the panel draws a window. Both scopes are stored so the figure can label which
            # number the reader is actually able to verify from the contours.
            img_d = T.dice_n(fgn == 2, gt8 == 2) if int((gt8 == 2).sum()) else None
            sub = (gt8 == 2)[y0:y0 + w, x0:x0 + w]
            crop_d = T.dice_n((fgn == 2)[y0:y0 + w, x0:x0 + w], sub) if int(sub.sum()) else None
            pub = pl['dice'].get(arm, {}).get('lat')
            if pub is not None and img_d is not None:
                gap = abs(float(img_d) - float(pub))
                gaps.append((gap, arm, st))
                if gap > LAT_TOL:
                    bad.append(f'{arm}/{st}: re-inferred whole-image lat Dice '
                               f'{float(img_d):.4f} vs scored artefact {pub:.4f} '
                               f'(gap {gap:.4f})')
            out[f'{arm}/' + st] = fgn[y0:y0 + w, x0:x0 + w].astype(np.int8)
            drows[i] = [-1.0 if img_d is None else float(img_d),
                        -1.0 if crop_d is None else float(crop_d),
                        -1.0 if pub is None else float(pub)]
            print(f'  {arm}/{st}: lat px in crop {int((out[f"{arm}/" + st] == 2).sum())}  '
                  f'lat Dice whole-image {"" if img_d is None else f"{float(img_d):.4f}"}'
                  f' (artefact {pub})  in-crop '
                  f'{"" if crop_d is None else f"{float(crop_d):.4f}"}', flush=True)
        out[f'{arm}/dice'] = np.array([drows.get(i, [-1.0] * 3) for i in range(len(picks))])
        out[f'{arm}/ep'] = np.array([ck.get('ep', -1)])
    need = [f'{arm}/{pl["stem"]}' for arm in runs for pl in picks]
    missing = [k for k in need if k not in out]
    print(f'coverage: arms={len(runs)} picks={len(picks)} cells={len(need)} '
          f'written={len(need) - len(missing)} missing={len(missing)}')
    if gaps:
        wg = max(gaps)
        print(f'provenance: {len(gaps)} of {len(need)} cells had a scored whole-image lat value '
              f'to compare against; largest gap {wg[0]:.6f} ({wg[1]}/{wg[2]})')
    else:
        print(f'provenance: 0 of {len(need)} cells comparable -- the check never ran')
    if missing:
        sys.exit(f'refusing to write a partial mask archive: {missing[:6]}')
    if bad:
        sys.exit('refusing to write an archive whose masks are not the scored predictions:\n  '
                 + '\n  '.join(bad))
    np.savez_compressed(os.path.join(HERE, 'logsnaps', f'quali_{target}_masks.npz'), **out)
    print(f'wrote logsnaps/quali_{target}_masks.npz ({len(out)} arrays)')


if __name__ == '__main__':
    main()
