"""D4 M3 data prep: tomato (Dataset792_Tomato_RecCV) as a near-domain target.

Why this split (audited 2026-11-25, see the route doc "M3 目标资产实测"):
  * 480 frames, 34 (camera,slot) plant units, 8 cameras. The same (camera,slot) recurs in
    several annotation batches ("anotado"/"corregido"/"segmentado"), so batches are NOT
    independent — the train/val/test cut is made at CAMERA level.
  * budgets are spent in plant units inside the training cameras (labels cost per plant).
  * label classes are 6 (dataset.json: bg=0, main root=1, lateral root=2, seed=3, hypocotil=4,
    aerial=5). Kept as 4 target classes: 0 bg, 1 main, 2 lateral, 3 = other organ. The source
    (Dataset790_ArabidopsisCR2Split) annotates seed/hypocotil/leaf/petiole as their own classes
    and coarse_from_src() groups exactly main|lateral as "root", so an explicit non-root organ
    class is what keeps source and target coarse semantics identical. Collapsing seed/hypocotyl/
    aerial into background instead would supervise ~3x more root-looking pixels as "bg" than the
    whole lateral class contains (sampled raw histogram: 1=185k, 2=59k, 3=100k, 4=128k, 5=151k px).
  * native 2464x3280 is halved: images with a BOX (area-average) filter so the ~9 px lateral
    strokes keep their mean intensity rather than aliasing, masks with NEAREST. ~4.5 px wide
    laterals at working size — the same order as wheat's 3 px lateral masks.

Outputs: datasets/d4/tomato/{masks/*.png, images/*.png, manifest.json, splits.json}
"""
import glob
import json
import os
import random
import collections

import numpy as np
from PIL import Image

RAW = os.path.join(os.environ.get('NNUNET_RAW', 'nnUNet_raw'), 'Dataset792_Tomato_RecCV')
OUT = os.path.join(os.environ.get('D4_ROOT', os.path.dirname(os.path.abspath(__file__))), 'tomato')
DS = 2                     # downsample factor
SEED = 20261125
# 1=main, 2=lateral, 3/4/5 (seed, hypocotyl, aerial) -> one non-root organ class
KEEP = {1: 1, 2: 2, 3: 3, 4: 3, 5: 3}

os.makedirs(OUT + '/masks', exist_ok=True)
os.makedirs(OUT + '/images', exist_ok=True)

stems = [os.path.basename(p)[:-9] for p in sorted(glob.glob(RAW + '/imagesTr/*.png'))]
records = []
for stem in stems:
    img = f'{RAW}/imagesTr/{stem}_0000.png'
    lab = f'{RAW}/labelsTr/{stem}.png'
    if not os.path.exists(lab):
        lab = f'{RAW}/labelsTr/{stem}_0000.png'
    if not (os.path.exists(img) and os.path.exists(lab)):
        continue
    parts = stem.split('__')
    batch = parts[0]
    slot = parts[1] if len(parts) > 1 else '?'
    camera = batch.split('_')[0]
    prov = next((t.lower() for t in ['anotado', 'segmentado', 'corregido', 'analizada']
                 if t in batch.lower()), 'unknown')
    records.append({'stem': stem, 'img': img, 'lab': lab, 'batch': batch,
                    'camera': camera, 'unit': f'{camera}|{slot}', 'provenance': prov})
print(f'cases: {len(records)}', flush=True)

done = 0
for r in records:
    mp = f"{OUT}/masks/{r['stem']}.png"
    ip = f"{OUT}/images/{r['stem']}.png"
    if not (os.path.exists(mp) and os.path.exists(ip)):
        lb = Image.open(r['lab']).convert('L')
        im = Image.open(r['img']).convert('L')
        sz = (im.width // DS, im.height // DS)
        lb.resize(sz, Image.NEAREST).point(lambda v: KEEP.get(v, 0)).save(mp)
        im.resize(sz, Image.BOX).save(ip)
        done += 1
    if done and done % 100 == 0:
        print(f'  rendered {done}/{len(records)}', flush=True)

for r in records:
    mp = f"{OUT}/masks/{r['stem']}.png"
    r['mask'] = mp
    r['img'] = f"{OUT}/images/{r['stem']}.png"
    r['group'] = r['unit']          # train.py budgets and bootstraps over 'group'
    arr = np.asarray(Image.open(mp))
    r['px_main'] = int((arr == 1).sum())
    r['px_lat'] = int((arr == 2).sum())
    r['px_other'] = int((arr == 3).sum())
    r['has_lat'] = r['px_lat'] > 0

json.dump(records, open(OUT + '/manifest.json', 'w'), indent=1)

# ---- splits: camera-level cut, plants as budget units ----
cams = sorted({r['camera'] for r in records})
rng = random.Random(SEED)
rng.shuffle(cams)
test_c = cams[:2]
val_c = cams[2:3]
train_c = cams[3:]
by_unit = collections.defaultdict(list)
for r in records:
    by_unit[r['unit']].append(r['stem'])


def units(cs):
    return sorted(u for u in by_unit if u.split('|')[0] in cs)


splits = {
    'seed': SEED,
    'unit': 'camera|slot (plant); train/val/test cut made at CAMERA level',
    'cameras': {'train': sorted(train_c), 'val': sorted(val_c), 'test': sorted(test_c)},
    'train': units(train_c), 'val': units(val_c), 'test': units(test_c),
    'images': {u: sorted(v) for u, v in by_unit.items()},
}
json.dump(splits, open(OUT + '/splits.json', 'w'), indent=1)
n = lambda us: sum(len(by_unit[u]) for u in us)
print(f"train {len(splits['train'])} units / {n(splits['train'])} imgs | "
      f"val {len(splits['val'])}/{n(splits['val'])} | test {len(splits['test'])}/{n(splits['test'])}")
ts = set(s for u in splits['test'] for s in by_unit[u])
trv = set(s for u in splits['train'] + splits['val'] for s in by_unit[u])
assert not (ts & trv), 'LEAK'
print('split disjointness: OK   lateral-bearing frames: '
      f"{sum(1 for r in records if r['has_lat'])}/{len(records)}")
