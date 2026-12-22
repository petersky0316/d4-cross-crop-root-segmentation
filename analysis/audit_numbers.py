import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    rows = list(csv.DictReader((ROOT / "evidence" / "contrasts.csv").open()))
    assert rows, "The canonical contrast inventory is empty"
    keys = [(r["target"], r["budget"], r["seed"], r["checkpoint"], r["arm_a"], r["arm_b"], r["metric"]) for r in rows]
    assert len(keys) == len(set(keys)), "Duplicate contrast cells"
    for r in rows:
        delta, lo, hi = (float(r[k]) for k in ("delta", "low", "high"))
        assert -1 <= lo <= delta <= hi <= 1, r
        assert int(r["groups"]) > 0, r
    print("Canonical contrast coverage:", len(rows), "unique rows; physical bounds valid")
    report = {}
    expected = {
        ("wheat", "srcpt_finetune", "genpt"): (50, 16, 6, 72),
        ("wheat", "genpt", "scratch"): (23, 21, 28, 72),
        ("wheat", "hiermix", "scratch"): (49, 13, 10, 72),
        ("wheat", "hiermix", "srcpt_finetune"): (24, 16, 32, 72),
        ("tomato", "srcpt_finetune", "genpt"): (20, 32, 2, 54),
        ("tomato", "hiermix", "scratch"): (37, 17, 0, 54),
        ("tomato", "hiermix", "srcpt_finetune"): (14, 39, 1, 54),
        ("rapeseed", "srcpt_finetune", "genpt"): (9, 0, 0, 9),
        ("rapeseed", "genpt", "scratch"): (2, 0, 7, 9),
    }
    for (target, a, b), wanted in expected.items():
        cells = [r for r in rows if r["target"] == target and r["arm_a"] == a and r["arm_b"] == b]
        counts = (sum(float(r["low"]) > 0 for r in cells), sum(float(r["low"]) <= 0 <= float(r["high"]) for r in cells), sum(float(r["high"]) < 0 for r in cells), len(cells))
        assert sum(counts[:3]) == counts[3]
        assert counts == wanted, ((target, a, b), counts, wanted)
        label = ":".join((target, a, b))
        report[label] = {"positive": counts[0], "overlapping": counts[1], "negative": counts[2], "total": counts[3]}
        print(label, "positive/overlapping/negative/total:", counts)
    for b in ("fullref", "fullref200"):
        cells = [r for r in rows if r["target"] == "wheat" and r["arm_a"] == "hiermix" and r["arm_b"] == b and r["metric"] == "lat"]
        assert len(cells) == 24 and all(float(r["high"]) < 0 for r in cells), (b, len(cells))
        lo, hi = min(float(r["delta"]) for r in cells), max(float(r["delta"]) for r in cells)
        print("Wheat lateral hiermix minus", b, "negative:", len(cells), "of", len(cells), "; delta range:", f"{lo:.4f}", f"{hi:.4f}")
        report["wheat:lateral:" + b] = {"negative": len(cells), "total": len(cells), "range": [lo, hi]}
    def select(**filters):
        return [r for r in rows if all(r[k] == str(v) for k, v in filters.items())]

    def value_range(cells, expected):
        got = (round(min(float(r['delta']) for r in cells), 4), round(max(float(r['delta']) for r in cells), 4))
        assert got == expected, (got, expected)
        return got

    duration = select(target='wheat', arm_a='fullref200', arm_b='fullref')
    assert len(duration) == 18 and {r['budget'] for r in duration} == {'0'}
    dur_counts = (sum(float(r['low']) > 0 for r in duration), sum(float(r['low']) <= 0 <= float(r['high']) for r in duration), sum(float(r['high']) < 0 for r in duration))
    assert dur_counts == (14, 4, 0), dur_counts
    report['reference_duration'] = dict(cells=18, counts=dur_counts, delta_range=value_range(duration, (-.0014, .0236)))
    for budget, negative, overlap in [(15, 18, 0), (40, 12, 6)]:
        twin = select(target='wheat', arm_a='hiermix200', arm_b='fullref200', budget=budget)
        assert len(twin) == 18
        assert sum(float(r['high']) < 0 for r in twin) == negative
        assert sum(float(r['low']) <= 0 <= float(r['high']) for r in twin) == overlap
    for b, expected_range in [('fullref', (-.1735, -.0108)), ('fullref200', (-.1906, -.0223))]:
        value_range(select(target='wheat', arm_a='hiermix', arm_b=b, metric='lat'), expected_range)
    value_range(select(target='wheat', arm_a='hiermix', arm_b='fullref', metric='lat', budget=15), (-.1735, -.0729))
    for seed, ck, metric, expected_delta in [(0, 'best', 'coarse', -.0013), (0, 'best', 'main', -.0009), (1, 'best', 'coarse', .0067), (1, 'best', 'main', .0073), (2, 'best', 'coarse', -.0595), (2, 'best', 'main', -.0638), (2, 'final', 'coarse', -.0231), (2, 'final', 'main', -.0229)]:
        cell = select(target='wheat', arm_a='hiermix', arm_b='fullref', budget=15, seed=seed, checkpoint=ck, metric=metric)
        assert len(cell) == 1
        assert round(float(cell[0]['delta']), 4) == expected_delta, (seed, ck, metric, cell)
    inventory = {}
    for r in rows:
        key = tuple(r[k] for k in ('target', 'arm_a', 'arm_b', 'budget', 'seed', 'metric'))
        inventory.setdefault(key, {})[r['checkpoint']] = r
    for target, expected_pairs, expected_flips in [('wheat', 351, 26), ('tomato', 225, 0)]:
        pairs = [v for k, v in inventory.items() if k[0] == target and set(v) == {'best', 'final'}]
        flips = sum((float(v['best']['low']) > 0 > float(v['final']['high'])) or (float(v['final']['low']) > 0 > float(v['best']['high'])) for v in pairs)
        assert (len(pairs), flips) == (expected_pairs, expected_flips), (target, len(pairs), flips)
        report[target + ':checkpoint'] = dict(pairs=len(pairs), interval_supported_reversals=flips)
        print(target, 'paired checkpoint inventory:', len(pairs), '; reversals:', flips)
    print('Exact g15 differences, lateral ranges and duration-control claims verified')
    (ROOT / "numeric_audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
