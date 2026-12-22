#!/usr/bin/env python
"""Print how close a contrast verdict is to flipping when the bootstrap stream changes.

gate.py fixes its resampling seed (13) because a verdict that moved between runs would be
worthless. The cost is that a printed `CI[+0.0002, ...]` looks equally firm whether the bound
sat at zero or a mile from it. This reader re-runs the *same* contrast -- same artefacts, same
groups, same NB -- over DRAWS resampling seeds and prints the tag each stream produces, so prose
can quote "the published tag survives 4 of 5 bootstrap streams" from a generator instead of from
a digit picked by hand. The per-group sign count is printed alongside because it is stream-free:
it is a property of the data, and a cell whose units split 4/4 while its mean gap is positive is
thin for a reason the CI width alone does not show.

Reads artefacts only; starts no jobs; writes nothing. The figures printed here are the only
bootstrap-seed numbers allowed into the manuscript.

Usage: gate.py env applies unchanged --
    PFX=m3t_ NG=4,8,16 python knife_edge.py
    (gate.py splits NG on commas but SEEDS/DRAWS on whitespace: `SEEDS=0,1,2` raises, it does not
     silently mis-scope -- `SEEDS="0 1 2"` is the form that works.)
    EDGE=0.005 python knife_edge.py          # widen the knife-edge window
    ALL=1 python knife_edge.py               # sweep every scored cell, not just knife-edge ones
    METRIC=coarse python knife_edge.py       # a non-primary column
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate  # noqa: E402  module import only runs the read-only ledger census

# 11/13/17/19/23: 13 is gate.py's own stream, so the list contains the published verdict rather
# than only alternatives to it -- an audit that cannot reproduce the number it is checking is
# indistinguishable from a second opinion.
DRAWS = [int(x) for x in os.environ.get('DRAWS', '11 13 17 19 23').split()]
EDGE = float(os.environ.get('EDGE', '0.002'))
METRIC = os.environ.get('METRIC', 'lat')
PART = os.environ.get('PART', 'test')
# The metric leg is hiermix against the opponents that own a fine head; a cell against any other
# arm has no published verdict to make sensitive.
ARMS = os.environ.get('ARMS', 'hiermix').split(',')


def tag(c):
    return 'WIN' if c['lo'] > 0 else ('lost' if c['hi'] < 0 else 'ns')


def fmt(v):
    """4 dp matches the published cells, but a bound of 3.7e-5 printed as `+0.0000` reads as
    "exactly zero" while the tally counts it as excluding 0 -- so a rounded-away bound prints
    in exponent form instead.
    """
    s = f'{v:+.4f}'
    return s if s not in ('+0.0000', '-0.0000') else f'{v:+.1e}'


def main():
    print(f'== bootstrap-seed sensitivity, {gate.LABEL}: {METRIC} on {PART}, gate stream + '
          f'{len(DRAWS)}-draw sweep {DRAWS}, knife-edge window |lo| <= {EDGE}')
    n_scanned = n_scored = n_edge = 0
    for a in ARMS:
        for g in gate.GROUPS:
            for other in gate.VS:
                for s in gate.SEEDS:
                    n_scanned += 1
                    c = gate.contrast(a, other, g, s, METRIC, PART)
                    if 'why' in c:
                        continue
                    n_scored += 1
                    cells = [(sd, gate.contrast(a, other, g, s, METRIC, PART, boot_seed=sd))
                             for sd in DRAWS]
                    tags = [tag(cc) for _, cc in cells]
                    edge = abs(c['lo']) <= EDGE
                    n_edge += edge
                    if not (edge or os.environ.get('ALL')):
                        continue
                    da, db = (gate.gvals(gate.run(x, g, s), METRIC, PART) for x in (a, other))
                    ks = sorted(set(da) & set(db))
                    d = np.array([da[k] - db[k] for k in ks])
                    pos, neg = int((d > 0).sum()), int((d < 0).sum())
                    # Counting the published tag among these is the point: an `ns` cell has
                    # lo < 0 in every stream by definition, so a lower-bound sign tally would
                    # report "5/5 negative" for it and read as a stable loss.
                    same = tags.count(tag(c))
                    print(f'  {a} - {other} g{g} s{s}: d={c["d"]:+.4f} '
                          f'CI[{c["lo"]:+.4f},{c["hi"]:+.4f}] {tag(c)}'
                          f'{"*" if c["thin"] else ""} n={c["n"]}'
                          f'{"*" if edge else ""} '
                          + ' '.join(f'{sd}:{fmt(cc["lo"])}' for sd, cc in cells))
                    print(f'      groups +{pos}/-{neg} (stream-free)   '
                          f'tags over draws: ' + ' '.join(f'{sd}={t}' for sd, t in zip(DRAWS, tags))
                          + ('' if same == len(DRAWS)
                             else f'  <- the published tag survives {same}/{len(DRAWS)} streams'))
    print(f'  scanned {n_scanned} cells, {n_scored} scored (rest pending/undefined), '
          f'{n_edge} inside the knife-edge window'
          + ('' if os.environ.get('ALL') else '; only windowed cells are listed above'))


if __name__ == '__main__':
    main()
