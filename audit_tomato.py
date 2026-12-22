"""M3 asset audit: Dataset792_Tomato_RecCV as a near-domain transfer target.

Questions this must answer before any GPU time is spent on tomato:
  1. group structure — is (batch, plant) really 68 independent plants, or do cameras
     recur across sessions (then the honest unit is the camera)?
  2. label provenance — the name suffixes say anotado / segmentado / corregido /
     Analizada, i.e. hand-annotated vs auto-segmented; a test set must not mix them silently.
  3. class presence — how many frames actually contain lateral pixels (the primary metric).
  4. feasibility of full-image eval at native 2464x3280 vs a downsampled working size,
     including how much lateral area survives downsampling.
"""
import glob
import os
import re
import collections
import json

import numpy as np
from PIL import Image

RAW = os.path.join(os.environ.get('NNUNET_RAW', 'nnUNet_raw'), 'Dataset792_Tomato_RecCV')
OUT = os.path.join(os.environ.get('D4_ROOT', os.path.dirname(os.path.abspath(__file__))), 'tomato_audit.json')
CLS = {0: 'bg', 1: 'main', 2: 'lat', 3: 'seed', 4: 'hypo', 5: 'aerial'}

recs = []
for ip in sorted(glob.glob(RAW + '/imagesTr/*.png')):
    stem = os.path.basename(ip)[:-9]                      # drop "_0000.png"
    lp = f'{RAW}/labelsTr/{stem}.png'
    lp2 = f'{RAW}/labelsTr/{stem}_2.png'
    lab = lp if os.path.exists(lp) else (lp2 if os.path.exists(lp2) else None)
    if lab is None:
        continue
    parts = stem.split('__')
    batch = parts[0]                                       # camera + annotation session
    slot = parts[1] if len(parts) > 1 else '?'             # physical plant position
    m = re.search(r'(anotado|segmentado|corregido|Analizada|analizada)', batch, re.I)
    recs.append({'stem': stem, 'img': ip, 'lab': lab, 'batch': batch, 'slot': slot,
                 # same slot in the same rig is the same plant lineage across sessions,
                 # so the leak-free unit is (camera, slot) = 34 groups, not (batch, slot) = 68
                 'unit': f'{batch.split("_")[0]}|{slot}',
                 'camera': batch.split('_')[0],
                 'provenance': (m.group(1).lower() if m else 'unknown')})

prov = collections.Counter(r['provenance'] for r in recs)
print(f'cases: {len(recs)}  provenance: {dict(prov)}', flush=True)

# --- 1. do cameras recur across batches? ---
cb = collections.defaultdict(set)
for r in recs:
    cb[r['camera']].add(r['batch'])
print('batches per camera:', {c: len(b) for c, b in sorted(cb.items())}, flush=True)
units = collections.defaultdict(list)
for r in recs:
    units[r['unit']].append(r['stem'])
print(f'units (camera,slot): {len(units)}  frames/unit: min {min(len(v) for v in units.values())} '
      f'max {max(len(v) for v in units.values())}', flush=True)

# --- 3./4. per-class pixel presence at native and at half resolution ---
stats = []
for i, r in enumerate(recs):
    if i % 50 == 0:
        print(f'  scan {i}/{len(recs)}', flush=True)
    a = np.asarray(Image.open(r['lab']))
    if a.ndim == 3:
        a = a[..., 0]
    cnt = {CLS[k]: int((a == k).sum()) for k in CLS}
    h = a[::2, ::2]                                        # nearest-neighbour half size
    cnt_h = {CLS[k]: int((h == k).sum()) for k in CLS}
    stats.append({'unit': r['unit'], 'camera': r['camera'], 'provenance': r['provenance'],
                  'shape': list(a.shape), 'native': cnt, 'half': cnt_h,
                  'lat_frac_kept': (cnt_h['lat'] / cnt['lat']) if cnt['lat'] else None})
json.dump({'n': len(stats), 'stats': stats}, open(OUT, 'w'))

lat = np.array([s['native']['lat'] for s in stats], float)
main = np.array([s['native']['main'] for s in stats], float)
tot = np.array([sum(s['native'].values()) for s in stats], float)
kept = [s['lat_frac_kept'] for s in stats if s['lat_frac_kept'] is not None]
print(f'frames with lateral pixels: {int((lat > 0).sum())}/{len(stats)}', flush=True)
print(f'mean pixel share  main {main.mean()/tot.mean():.4f}  lateral {lat.mean()/tot.mean():.4f}',
      flush=True)
print(f'half-res lateral area kept: mean {np.mean(kept):.3f} median {np.median(kept):.3f} '
      f'min {np.min(kept):.3f}', flush=True)
bprov = collections.defaultdict(set)
for s in stats:
    bprov[s['camera']].add(s['provenance'])
print('provenance per camera:', {k: sorted(v) for k, v in sorted(bprov.items())}, flush=True)
lat_by_prov = collections.defaultdict(list)
for s in stats:
    lat_by_prov[s['provenance']].append(s['native']['lat'] > 0)
print('lateral presence by provenance:',
      {k: f'{np.mean(v):.2f} of {len(v)}' for k, v in lat_by_prov.items()}, flush=True)
shapes = collections.Counter(tuple(s['shape']) for s in stats)
print('label shapes:', dict(shapes), flush=True)
