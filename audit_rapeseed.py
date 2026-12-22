"""Audit RootNav 2.0 rapeseed before it becomes a target: pairing, hierarchy, grouping, image size.

The route doc claims 91/14/15 and "4-5 groupable units"; this turns that claim into per-file
evidence, because a case study with n groups that small must state its units exactly.
Nothing here trains — it only reads RSML + image headers.
"""
import glob
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from PIL import Image

RS = os.path.join(os.environ.get('ROOTNAV2_ROOT', '../rootnav2'), 'rapeseed_extract/Rapeseed')
OUT = os.path.join(os.environ.get('D4_ROOT', os.path.dirname(os.path.abspath(__file__))), 'rapeseed_audit.json')

img_by_key = {}
for d in ['train', 'val', 'test']:
    for p in glob.glob(f'{RS}/{d}/*'):
        img_by_key.setdefault(os.path.basename(p).rsplit('.', 1)[0].lower(), (p, d))

def walk(root_el, depth, acc):
    """RootNav nests <root> under <root>: depth 1 = primary, 2 = first-order lateral."""
    pl = root_el.find('geometry/polyline')
    acc['lines'][depth] += 1
    if pl is not None:
        acc['pts'][depth] += len(pl.findall('point'))
    for ch in root_el.findall('root'):
        walk(ch, depth + 1, acc)

rows = []
for rp in sorted(glob.glob(f'{RS}/RSML/*.rsml')):
    key = os.path.basename(rp)[:-5]
    r = {'rsml': os.path.basename(rp), 'key': key}
    try:
        t = ET.parse(rp).getroot()
    except Exception as e:                                # noqa: BLE001
        r['parse_error'] = str(e)
        rows.append(r)
        continue
    md = t.find('metadata')
    im = md.find('image') if md is not None else None
    r['img_label'] = (im.findtext('label') or '').strip() if im is not None else ''
    r['sha256'] = (im.findtext('sha256') or '').strip().lower() if im is not None else ''
    r['user'] = md.findtext('user') if md is not None else ''
    acc = {'lines': Counter(), 'pts': Counter()}
    n_plant = 0
    scene = t.find('scene')
    for pl_el in (scene.findall('plant') if scene is not None else []):
        n_plant += 1
        for rt in pl_el.findall('root'):
            walk(rt, 1, acc)
    r['n_plant'] = n_plant
    r['lines'] = {str(k): v for k, v in sorted(acc['lines'].items())}
    r['n_main'] = acc['lines'][1]
    r['n_lat'] = sum(v for k, v in acc['lines'].items() if k >= 2)
    r['max_depth'] = max(acc['lines']) if acc['lines'] else 0
    r['n_pts'] = sum(acc['pts'].values())
    hit = img_by_key.get(key.lower())
    if hit is None and r['img_label']:
        hit = img_by_key.get(r['img_label'].rsplit('.', 1)[0].lower())
    r['img_found'] = bool(hit)
    if hit:
        r['img_path'], r['official_split'] = hit
        try:
            with Image.open(hit[0]) as I:
                r['w'], r['h'] = I.size
            if r['sha256']:
                r['sha_match'] = hashlib.sha256(open(hit[0], 'rb').read()).hexdigest() == r['sha256']
        except Exception as e:                            # noqa: BLE001
            r['img_error'] = str(e)
    # grouping fields from the two naming conventions actually present in this release
    m = re.match(r'^([ABCDs])_osr_(\d+)', key)
    if m:
        r['style'] = 'osr'
        r['batch'] = m.group(1)
        r['unit'] = f'osr-batch-{m.group(1)}'
    else:
        m2 = re.search(r'RUN(\d+)', key)
        rr = re.search(r'R(\d+)-T(\d+)-C(\d+)', key)
        pl = re.search(r'P(\d+)', key)
        st = re.search(r'S(\d+)', key)
        r['style'] = 'TC' if m2 else 'other'
        r['run'] = m2.group(1) if m2 else ''
        r['replicate'] = rr.group(1) if rr else ''
        r['treat'] = rr.group(2) if rr else ''
        r['plate'] = rr.group(3) if rr else ''
        r['well'] = pl.group(1) if pl else ''
        r['seed'] = st.group(1) if st else ''
        r['unit'] = (f'TC-R{r["replicate"]}T{r["treat"]}C{r["plate"]}'
                     if rr else f'TC-{key[:12]}')
    rows.append(r)

by_split = defaultdict(list)
for r in rows:
    by_split[r.get('official_split', 'UNPAIRED')].append(r)

rep = {'n_rsml': len(rows),
       'parse_error': [r['rsml'] for r in rows if 'parse_error' in r],
       'unpaired': [r['rsml'] for r in rows if not r.get('img_found')],
       'sha': Counter(str(r.get('sha_match', 'no-sha-in-rsml')) for r in rows),
       'style x split': {f'{r["style"]}/{r.get("official_split")}': 0 for r in rows}}
for r in rows:
    k = f'{r["style"]}/{r.get("official_split")}'
    rep['style x split'][k] = rep['style x split'].get(k, 0) + 1
for s, rs in by_split.items():
    units = Counter(r['unit'] for r in rs)
    rep[s] = {'n': len(rs), 'n_units': len(units), 'units': dict(units.most_common()),
              'size': Counter(f'{r.get("w")}x{r.get("h")}' for r in rs).most_common(4),
              'depth': Counter(r['max_depth'] for r in rs).most_common(),
              'main_lines': sum(r['n_main'] for r in rs),
              'lat_lines': sum(r['n_lat'] for r in rs),
              'lat_per_img': [r['n_lat'] for r in rs]}
rep['group_units_global'] = dict(Counter(r['unit'] for r in rows).most_common())
json.dump({'rows': rows, 'report': rep}, open(OUT, 'w'), indent=1, default=str)
slim = {k: v for k, v in rep.items() if k not in ('style x split',)}
print(json.dumps(slim, indent=1, default=str)[:3000])
print('cross-tab style/split:', json.dumps(rep['style x split'], default=str))
