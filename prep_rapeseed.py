"""D4 M3 target prep: RootNav 2.0 rapeseed (Brassica napus) as the oilseed-crop case study.

Audited first (audit_rapeseed.py, 2026-11-25) — the numbers below are what forced this design:
  * 120 RSML, 120/120 paired with an image, 0 parse errors; every file has exactly one depth-1
    root (n_main = 1) and depth-2 children only (max_depth = 2), i.e. the same "lateral =
    first-order" semantics as wheat and tomato. 3 target classes {0 bg, 1 main, 2 lateral};
    rapeseed GT annotates roots only, so bg is genuine background (as in wheat).
  * the release contains TWO campaigns, and the official split follows them perfectly:
      train/val  = "X_osr_NNNN" series, 105 imgs, 1916x2500, annotated 2018 (users stxjaa/sbzmpp)
      test       = "19-09-13_TC_..._RUN13_..." series, 15 imgs, 2072x2848, annotated 2019 (sbzjaa)
    so the official test is a cross-campaign test by construction, not a random sample.
  * the official split also LEAKS: batch D supplies 12 train and 13 val images, and one val
    file is a leftover named "stupiditytes" (dropped here, 119 used).
  * groupable units: osr batches A(27)/B(26)/C(26)/D(25); TC units keyed by
    RUN/replicate/treatment/plate = 9 units of 1-3 images. sha256 exists only in the TC RSMLs
    and matches 15/15, so the image<->GT pairing of the test campaign is verified, not assumed.

Splits written here (group = whole batch or whole TC plate unit, so no unit is ever in two parts):
  splits.json          primary: train = osr A|B|C (79), val = osr D (24), test = TC (15, 9 units).
                       Selection never sees the test campaign; the direction tested is
                       2018-batches -> 2019-campaign, which is the harder and the honest one.
  splits_lobo{X}.json  same-campaign control, one file per held-out batch X in A,B,C,D:
                       train = other two of A|B|C|D minus one, val = a third batch, test = batch X.
                       Four folds = four independent units for a sign test within one campaign.

Outputs: datasets/d4/rapeseed/{masks/*.png, manifest.json, splits.json, splits_lobo*.json}
"""
import glob
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter

from PIL import Image, ImageDraw

ROOT = os.environ.get('ROOTNAV2_ROOT', '../rootnav2')
RS = f'{ROOT}/rapeseed_extract/Rapeseed'
OUT = os.path.join(os.environ.get('D4_ROOT', os.path.dirname(os.path.abspath(__file__))), 'rapeseed')
MASK_W = {'main': 5, 'lat': 3}          # same centreline convention as prep_wheat.py
SEED = 20261125

os.makedirs(f'{OUT}/masks', exist_ok=True)

img_by_key = {}
for d in ['train', 'val', 'test']:
    for p in glob.glob(f'{RS}/{d}/*'):
        img_by_key.setdefault(os.path.basename(p).rsplit('.', 1)[0].lower(), (p, d))


def collect_lines(root_el, out, is_child):
    cls = 2 if is_child else 1
    for pl in root_el.findall('geometry/polyline'):
        pts = [(float(pt.get('x')), float(pt.get('y'))) for pt in pl.findall('point')]
        if len(pts) >= 2:
            out.append((cls, pts))
    for ch in root_el.findall('root'):
        collect_lines(ch, out, True)


def rasterize(rsml, img_path, out_path):
    r = ET.parse(rsml).getroot()
    W, H = Image.open(img_path).size
    im = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(im)
    lat, main, depth = [], [], Counter()
    for plant in r.find('scene').findall('plant'):
        for rt in plant.findall('root'):
            segs = []
            collect_lines(rt, segs, False)
            for cls, pts in segs:
                (lat if cls == 2 else main).append(pts)
                depth[cls] += 1
    for pts in lat:
        d.line(pts, fill=2, width=MASK_W['lat'], joint='curve')
    for pts in main:
        d.line(pts, fill=1, width=MASK_W['main'], joint='curve')
    im.save(out_path)
    return len(main), len(lat), max(depth)


def unit_of(key):
    """Group = the largest unit that shares one plant/batch. Two naming conventions exist."""
    m = re.match(r'^([ABCD])_osr_\d+', key)
    if m:
        return 'osr', f'RAP|osr|{m.group(1)}'
    rr = re.search(r'R(\d+)-T(\d+)-C(\d+)', key)
    if rr:
        return 'TC', f'RAP|TC|R{rr.group(1)}T{rr.group(2)}C{rr.group(3)}'
    return 'other', f'RAP|other|{key[:16]}'


rows, skipped = [], []
for rp in sorted(glob.glob(f'{RS}/RSML/*.rsml')):
    key = os.path.basename(rp)[:-5]
    hit = img_by_key.get(key.lower())
    if hit is None:
        skipped.append((key, 'no image'))
        continue
    img_path, official = hit
    if 'stupidity' in key.lower():
        skipped.append((key, 'leftover test file in release'))
        continue
    n_main, n_lat, depth = rasterize(rp, img_path, f'{OUT}/masks/{key}.png')
    fam, grp = unit_of(key)
    rows.append({'stem': key, 'rsml': rp, 'img': img_path, 'official': official,
                 'hier': depth >= 2, 'group': grp, 'family': fam,
                 'n_main': n_main, 'n_lat': n_lat,
                 'mask': f'{OUT}/masks/{key}.png'})

json.dump(rows, open(f'{OUT}/manifest.json', 'w'), indent=1)
units = sorted({r['group'] for r in rows})
per_unit = Counter(r['group'] for r in rows)

# ---- primary split: 3 osr batches train, 1 osr batch val, whole TC campaign test ----
osr = [u for u in units if '|osr|' in u]
tc = [u for u in units if '|TC|' in u]
# batch D is the smallest osr batch after dropping the leftover file -> cleanest val unit
val_unit = min(osr, key=lambda u: per_unit[u])
sp = {'seed': SEED, 'unit': 'batch(osr A-D) / RUN-replicate-treatment-plate(TC)',
      'images': {u: [r['stem'] for r in rows if r['group'] == u] for u in units},
      'train': [u for u in osr if u != val_unit], 'val': [val_unit], 'test': tc}
json.dump(sp, open(f'{OUT}/splits.json', 'w'), indent=1)

# ---- leave-one-batch-out control splits, same campaign ----
for held in osr:
    rest = [u for u in osr if u != held]
    # deterministic val choice: first remaining unit under a hash order, never the held-out one
    order = sorted(rest, key=lambda u: hashlib.md5(f'{SEED}|{u}'.encode()).hexdigest())
    folds = {'seed': SEED, 'unit': sp['unit'], 'images': sp['images'],
             'train': [u for u in rest if u != order[0]], 'val': [order[0]], 'test': [held]}
    tag = held.split('|')[-1]
    json.dump(folds, open(f'{OUT}/splits_lobo{tag}.json', 'w'), indent=1)

n_img = sum(per_unit.values())
print(f'rapeseed: {len(rows)} images rasterised, {n_img} px-masks, skipped={skipped}')
print('units:', dict(per_unit))
print('primary split: train', sp['train'], 'val', sp['val'], 'test units', len(sp['test']))
for part in ['train', 'val', 'test']:
    print(f'  {part}: {sum(len(sp["images"][u]) for u in sp[part])} images / {len(sp[part])} units')
for held in osr:
    tag = held.split('|')[-1]
    f = json.load(open(f'{OUT}/splits_lobo{tag}.json'))
    print(f'  lobo{tag}: train={f["train"]} val={f["val"]} test={f["test"]} '
          f'({sum(len(f["images"][u]) for u in f["test"])} imgs)')
disj = [len(set(sp[a]) & set(sp[b])) for a in ['train', 'val'] for b in ['train', 'val', 'test'] if a != b]
print('cross-part unit overlap (must be all zero):', disj)
lat0 = [r['stem'] for r in rows if r['n_lat'] == 0]
print(f'images with no lateral line: {len(lat0)} {lat0[:5]}')
