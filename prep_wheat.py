"""D4 M1 data prep: leak-free wheat re-split + hierarchy mask rasterization.

Sources: datasets/rootnav2/wheat_extract/Wheat (images + GT RSML, audited in AUDIT.md).
Outputs: datasets/d4/wheat/
  masks/<stem>.png         rasterized {0 bg,1 main,2 lateral}
  manifest.json            per-image record: group, family, n_roots, mask path, official split
  splits.json              group-level train/val/test (stratified by experiment family)
Rendering convention: polyline centerlines, main width 5 px drawn over lateral width 3 px.
RSML point coords are pixel-space in every batch (verified: all points within image bounds).
"""
import xml.etree.ElementTree as ET
import glob, os, json, random, hashlib
from collections import defaultdict
from PIL import Image, ImageDraw

ROOT = os.environ.get('ROOTNAV2_ROOT', '../rootnav2')
RS = ROOT + '/wheat_extract/Wheat'
OUT = os.path.join(os.environ.get('D4_ROOT', os.path.dirname(os.path.abspath(__file__))), 'wheat')
MASK_W = {'main': 5, 'lat': 3}
SEED = 20261125

os.makedirs(OUT + '/masks', exist_ok=True)

def group(tag):
    p = tag.split(',')
    exp = p[0]
    if exp == 'INEW_exp2':
        return (exp, p[1], p[2])
    if exp == 'MP0116':
        return (exp, p[1], '')
    if exp == 'RIALTO_6DNIL':
        return (exp, p[1], p[3])
    if exp.startswith('RSDH'):
        tr = p[2] if len(p) >= 4 else ''
        return (exp, p[1], tr)
    return (exp, p[1] if len(p) > 1 else '', '')

def family(tag):
    e = tag.split(',')[0]
    if e.startswith('RSDH'):
        return 'RSDH'
    return e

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
    lat_segs = []
    main_segs = []
    for plant in r.find('scene').findall('plant'):
        for rt in plant.findall('root'):
            segs = []
            collect_lines(rt, segs, False)
            for cls, pts in segs:
                (lat_segs if cls == 2 else main_segs).append(pts)
    for pts in lat_segs:
        d.line(pts, fill=2, width=MASK_W['lat'], joint='curve')
    for pts in main_segs:
        d.line(pts, fill=1, width=MASK_W['main'], joint='curve')
    im.save(out_path)
    return len(main_segs), len(lat_segs)

# ---- pass 1: collect images, hierarchy classification, groups ----
img_by_stem = {}
for d in ['Train', 'Val', 'Test']:
    for p in glob.glob(RS + '/' + d + '/*.jpg'):
        img_by_stem.setdefault(os.path.basename(p)[:-4], (p, d))
assert len(img_by_stem) == 3526, len(img_by_stem)

records = []
for f in sorted(glob.glob(RS + '/RSML/*.rsml')):
    stem = os.path.basename(f)[:-5].strip()
    if stem not in img_by_stem:
        continue
    r = ET.parse(f).getroot()
    has_kid = any(rt.findall('root') for p in r.find('scene').findall('plant') for rt in p.findall('root'))
    img, off = img_by_stem[stem]
    records.append({'stem': stem, 'rsml': f, 'img': img, 'official': off,
                    'hier': bool(has_kid), 'group': '|'.join(group(stem)), 'family': family(stem)})

hier = [x for x in records if x['hier']]
print(f"images matched: {len(records)}  hierarchical: {len(hier)}")

# ---- pass 2: rasterize ----
todo = 0
for x in hier:
    mp = OUT + '/masks/' + x['stem'] + '.png'
    if not os.path.exists(mp):
        todo += 1
print(f'masks to render: {todo}')
for i, x in enumerate(hier):
    mp = OUT + '/masks/' + x['stem'] + '.png'
    if not os.path.exists(mp):
        nm, nl = rasterize(x['rsml'], x['img'], mp)
        x['n_main'], x['n_lat'] = nm, nl
    if (i + 1) % 500 == 0:
        print(f'  {i+1}/{len(hier)}', flush=True)

for x in hier:
    mp = OUT + '/masks/' + x['stem'] + '.png'
    x['mask'] = mp
    if 'n_main' not in x:
        r = ET.parse(x['rsml']).getroot()
        nm = nl = 0
        for pl in r.find('scene').findall('plant'):
            for rt in pl.findall('root'):
                nm += 1
                nl += len(rt.findall('root'))
        x['n_main'], x['n_lat'] = nm, nl

json.dump(hier, open(OUT + '/manifest.json', 'w'), indent=1)

# ---- pass 3: group-level stratified split ----
groups = defaultdict(list)
for x in hier:
    groups[x['group']].append(x['stem'])
gfam = {g: family(g.split('|')[0]) for g in groups}
print('groups:', len(groups), 'by family:',
      {f: sum(1 for g in groups if gfam[g] == f) for f in sorted(set(gfam.values()))})

by_fam = defaultdict(list)
for g in groups:
    by_fam[gfam[g]].append(g)
rng = random.Random(SEED)
test_g, val_g = set(), set()
for fam, gs in sorted(by_fam.items()):
    gs = sorted(gs)
    rng.shuffle(gs)
    k_t = max(1, round(0.12 * len(gs)))
    k_v = max(1, round(0.10 * len(gs)))
    test_g.update(gs[:k_t])
    val_g.update(gs[k_t:k_t + k_v])
train_g = [g for g in sorted(groups) if g not in test_g and g not in val_g]
splits = {
    'seed': SEED, 'unit': 'group(exp,genotype/plate,treatment)',
    'train': sorted(train_g),
    'val': sorted(g for g in groups if g in val_g),
    'test': sorted(g for g in groups if g in test_g),
    'images': {g: sorted(groups[g]) for g in groups},
}
json.dump(splits, open(OUT + '/splits.json', 'w'), indent=1)
n_img = lambda gl: sum(len(groups[g]) for g in gl)
print(f"train groups {len(splits['train'])} imgs {n_img(splits['train'])} | "
      f"val {len(splits['val'])}/{n_img(splits['val'])} | test {len(splits['test'])}/{n_img(splits['test'])}")
# leakage guard
ts = set(s for g in splits['test'] for s in groups[g])
trv = set(s for g in splits['train'] + splits['val'] for s in groups[g])
assert not (ts & trv), 'LEAK'
print('split disjointness: OK')
