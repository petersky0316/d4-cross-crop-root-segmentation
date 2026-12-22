#!/usr/bin/env python3
"""Export existing, receipt-gated auxiliary evidence; never train or infer."""
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics as st
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
D4 = ROOT / 'datasets' / 'd4'
OUT = Path(__file__).resolve().parent / 'evidence'
sys.dont_write_bytecode = True
INPUTS = {}
STATUSES = ('estimable', 'aggregate_only', 'structural_no_head', 'missing_artifact',
            'unreceipted', 'endpoint_not_final', 'no_reference', 'missing_config',
            'insufficient_groups', 'no_shared_images', 'not_scheduled')


def remember(path):
    path = Path(path)
    if path.is_file():
        INPUTS.setdefault(str(path), hashlib.sha256(path.read_bytes()).hexdigest())
    return str(path)


def bind(ckpt, lobo=False):
    # Gate reads these at import time. Reset overrides before BOTH import and reload.
    for key in ('ABL_ARMS', 'REF', 'CAP_RUNS', 'FOLDS', 'LOBO_ARMS', 'PAIRS', 'MINCL'):
        os.environ.pop(key, None)
    os.environ.update(D4_ROOT=str(D4), CKPT=ckpt, PFX='m3rl' if lobo else 'm2_',
                      NG='2' if lobo else '15,40,80,125', SEEDS='0' if lobo else '0 1 2',
                      LABEL='rapeseed LOBO' if lobo else 'wheat M2 ablations',
                      CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    if str(D4) not in sys.path:
        sys.path.insert(0, str(D4))
    gate = importlib.reload(importlib.import_module('gate'))
    reporter = importlib.reload(importlib.import_module(
        'lobo_report' if lobo else 'ablation_report'))
    assert reporter.gate is gate and reporter.CKPT == ckpt
    assert gate.D4 == str(D4) and gate.GROUPS == ([2] if lobo else [15, 40, 80, 125])
    for path in [D4 / 'gate.py', Path(reporter.__file__), *map(Path, gate.LOGS)]:
        remember(path)
    return gate, reporter


def evidence_paths(gate, rn, part):
    base = Path(gate.RUNS) / rn
    return (remember(base / f'eval_{part}{gate.SFX}_per_img.json'),
            remember(base / f'eval_{part}{gate.SFX}.json'))


def admission(gate, rn, part='test', per_image=True):
    """Explain rejection only; positive values ALWAYS come from reporter APIs."""
    per, header = evidence_paths(gate, rn, 'source' if part == 'src' else part)
    needed = per if per_image else header
    if not Path(needed).is_file():
        return 'missing_artifact', f'Absent {needed}'
    if not gate.quotable(rn, gate.SFX, part):
        return 'unreceipted', f'gate.quotable rejects {rn} [{gate.CKPT}, {part}]'
    if gate.SFX and (not Path(header).is_file()
                     or json.loads(Path(header).read_text()).get('ckpt') != 'final'):
        return 'endpoint_not_final', f'No ckpt=final header in {header}; best-copy not admitted'
    return None, ''


def counts(rows):
    c = Counter(row['status'] for row in rows)
    return {key: c[key] for key in STATUSES}


def wheat(ckpt):
    gate, ab = bind(ckpt)
    rows, cells, families = [], [], {}
    for family in ab.FAMS:
        runs = ab.dirs(family)
        provenance = []
        if not runs:
            for part in ('test', 'source'):
                for metric in ab.METRICS:
                    rows.append(dict(checkpoint=ckpt, family=family, part=part, metric=metric,
                                     cap_flag=False, promotion_eligible=False,
                                     status='not_scheduled', reason='No directory returned by ablation_report.dirs'))
        for rn in runs:
            remember(Path(gate.RUNS) / rn / 'config.json')
            config = ab.cfg(rn)
            ng, seed, epochs = (config.get(k) for k in ('n_groups', 'seed', 'epochs'))
            suffix = ab._s(rn)
            mismatch = ab._suf_seed(suffix) != seed  # diagnostic ONLY; never a pairing seed
            capped = (family, suffix) in ab.CAP
            provenance.append(dict(run=rn, suffix=suffix, recorded_seed=seed,
                                   suffix_seed_mismatch=mismatch, budget=ng, epochs=epochs,
                                   cap_flag=capped))
            missing_config = any(config.get(k) is None for k in ('n_groups', 'seed', 'epochs'))
            hits = [] if missing_config else ab.ref_for(ng, seed, epochs)
            for ref in hits:
                remember(Path(gate.RUNS) / ref / 'config.json')
                rc = ab.cfg(ref)
                assert (rc.get('n_groups'), rc.get('seed'), rc.get('epochs')) == (ng, seed, epochs)
            rb = hits[0] if hits else ''  # same deterministic reference choice as reporter.main
            base = dict(checkpoint=ckpt, run=rn, suffix=suffix, recorded_seed=seed,
                        suffix_seed_mismatch=mismatch, family=family, config_arm=config.get('arm'),
                        budget=ng, label_fraction=config.get('budget'), epochs=epochs,
                        reference=rb, reference_candidates=';'.join(hits), cap_flag=capped,
                        promotion_eligible=False)
            if not hits:
                for part in ('test', 'source'):
                    for metric in ab.METRICS:
                        rows.append(dict(base, part=part, metric=metric,
                                         status='missing_config' if missing_config else 'no_reference',
                                         reason='No reference at the same recorded seed, n_groups and epochs'))
                continue
            for metric in ab.METRICS:
                result = ab.pair(rn, rb, metric)
                cells.append((family, rn, metric, result))
                ap, ah = evidence_paths(gate, rn, 'test')
                bp, bh = evidence_paths(gate, rb, 'test')
                row = dict(base, part='test', metric=metric, data_source=ap, reference_data_source=bp,
                           header=ah, reference_header=bh, reporter_reason=result.get('why', ''),
                           reason='', ci_unit='paired test groups')
                if 'd' in result:
                    assert gate.quotable(rn, gate.SFX, 'test') and gate.quotable(rb, gate.SFX, 'test')
                    row.update(status='estimable', delta=result['d'], ci_low=result['lo'],
                               ci_high=result['hi'], n=result['n'], thin_pool=result['thin'])
                else:
                    status, why = admission(gate, rn)
                    if not status:
                        status, why = admission(gate, rb)
                    if not status:
                        status = 'structural_no_head' if result['why'].startswith('no ') else 'insufficient_groups'
                        why = result['why']
                    row.update(status=status, reason=why)
                rows.append(row)
            a, note_a = ab.src_leg(rn)
            b, note_b = ab.src_leg(rb)
            _, ah = evidence_paths(gate, rn, 'source')
            _, bh = evidence_paths(gate, rb, 'source')
            for metric in ab.METRICS:
                row = dict(base, part='source', metric=metric, data_source=ah, reference_data_source=bh,
                           ci_unit='', reason=ab.SRC_NOTE, reporter_reason=f'{note_a}; reference {note_b}')
                if a is None or b is None:
                    status, why = admission(gate, rn if a is None else rb, 'src', False)
                    assert status is not None
                    row.update(status=status, reason=why)
                else:
                    va = a.get('src_retention_val_fine_dice', {}).get(metric)
                    vb = b.get('src_retention_val_fine_dice', {}).get(metric)
                    row.update(n=a.get('n'), reference_n=b.get('n'))
                    if va is None or vb is None:
                        row.update(status='structural_no_head', reason=f'One admitted source leg has no {metric} head')
                    else:
                        assert gate.quotable(rn, gate.SFX, 'src') and gate.quotable(rb, gate.SFX, 'src')
                        row.update(status='aggregate_only', absolute_mean=va, reference_mean=vb, delta=va - vb)
                rows.append(row)
        families[family] = dict(runs=provenance, run_count=len(runs),
                                distinct_recorded_seeds=sorted({p['recorded_seed'] for p in provenance
                                                               if p['recorded_seed'] is not None}),
                                suffix_mismatches=sum(p['suffix_seed_mismatch'] for p in provenance))
    checked, differences = ab.selfcheck(cells)
    assert differences == 0
    def tally(pool):
        return {m: dict(estimable=len(xs := [r for r in pool if r['part'] == 'test'
                                            and r['metric'] == m and r['status'] == 'estimable']),
                        positive_interval=sum(r['ci_low'] > 0 for r in xs),
                        negative_interval=sum(r['ci_high'] < 0 for r in xs),
                        interval_contains_zero=sum(r['ci_low'] <= 0 <= r['ci_high'] for r in xs))
                for m in ab.METRICS}
    coverage = dict(row_count=len(rows), status_counts=counts(rows), families=families,
                    part_status_counts={p: counts([r for r in rows if r['part'] == p]) for p in ('test', 'source')},
                    paired_run_count=len({r['run'] for r in rows if r.get('reference')}),
                    selfcheck=dict(cells_checked=checked, differences=differences, vacuous=not bool(checked)),
                    ledgers=gate.REC_BY_LOG, unreceipted_artifacts=sorted(gate.NOREC),
                    endpoint_rejections=sorted(gate.COPY_ART),
                    descriptive_test_tally=tally(rows),
                    capped_descriptive_test_tally=tally([r for r in rows if not r['cap_flag']]),
                    cap_runs=sorted({r['run'] for r in rows if r['cap_flag']}))
    return rows, coverage


def folds():
    gate, lo = bind('final', lobo=True)
    assert lo.NG == 2 and lo.FOLDS == ['A', 'B', 'C', 'D']
    rows, coverage = [], {}
    arms = list(dict.fromkeys(lo.ARMS + ['zeroshot'] + [a for pair in lo.PAIRS for a in pair]))
    for fold in lo.FOLDS:
        got, groups, paths = {}, set(), {}
        for arm in arms:
            rn = lo.name(fold, arm)
            path, header = evidence_paths(gate, rn, 'test')
            paths[arm] = path
            got[arm] = lo.imgs(rn)
            d = got[arm]
            if d is not None:
                assert gate.quotable(rn, gate.SFX, 'test')
                gs = {r['group'] for r in d.values()}
                assert len(gs) == 1, f'{fold}/{rn}: expected exactly one test batch, got {gs}'
                groups.update(gs)
            for metric in lo.METRICS:
                row = dict(checkpoint='final', fold=fold, training_budget=lo.NG if arm != 'zeroshot' else None,
                           row_type='absolute', arm=arm, run=rn, metric=metric, data_source=path, header=header,
                           test_batches=1, total_images=len(d) if d is not None else 0, reason='')
                if d is None:
                    status, why = admission(gate, rn)
                    row.update(status=status, reason=why, n_images=0, n_groups=0)
                else:
                    v = lo.vals(d, metric)
                    row.update(n_images=len(v), n_groups=len({d[k]['group'] for k in v}))
                    row.update(status='estimable', absolute_mean=st.mean(v.values())) if v else row.update(
                        status='structural_no_head', reason=f'Admitted arm scores no {metric} head')
                rows.append(row)
        assert len(groups) <= 1, f'Fold {fold}: arms do not score the same single batch'
        coverage[fold] = dict(test_batches=1, observed_test_groups=sorted(groups),
                              runs={arm: dict(run=lo.name(fold, arm), admitted=got[arm] is not None,
                                              total_images=len(got[arm]) if got[arm] is not None else 0)
                                    for arm in arms})
        for a, b in lo.PAIRS:
            da, db = got[a], got[b]
            for metric in lo.METRICS:
                row = dict(checkpoint='final', fold=fold, training_budget=lo.NG, row_type='paired',
                           arm=a, reference_arm=b, run=lo.name(fold, a), reference=lo.name(fold, b),
                           metric=metric, data_source=paths[a], reference_data_source=paths[b],
                           test_batches=1, n_images=0, n_groups=0, reason='')
                if da is None or db is None:
                    status, why = admission(gate, lo.name(fold, a if da is None else b))
                    row.update(status=status, reason=why)
                else:
                    va, vb = lo.vals(da, metric), lo.vals(db, metric)
                    keys = sorted(set(va) & set(vb))
                    if not keys:
                        row.update(status='structural_no_head' if not va or not vb else 'no_shared_images',
                                   reason='One admitted arm has no head' if not va or not vb else 'No shared image')
                    else:
                        assert all(da[k]['group'] == db[k]['group'] for k in keys)
                        ng = len({da[k]['group'] for k in keys})
                        assert ng == 1
                        row.update(status='estimable', delta=st.mean([va[k] - vb[k] for k in keys]),
                                   n_images=len(keys), n_groups=ng,
                                   absolute_mean=st.mean([va[k] for k in keys]),
                                   reference_mean=st.mean([vb[k] for k in keys]))
                rows.append(row)
    return rows, dict(row_count=len(rows), status_counts=counts(rows), folds=coverage,
                      row_type_status_counts={t: counts([r for r in rows if r['row_type'] == t])
                                              for t in ('absolute', 'paired')},
                      pairs=[list(p) for p in lo.PAIRS], arms=arms, ledgers=gate.REC_BY_LOG,
                      convention='final', training_budget=lo.NG,
                      explanation='Each fold tests exactly ONE batch. Means use admitted per-image values; '
                                  'paired differences use shared stems scored by both heads. Images are not '
                                  'independent test batches. No CI or significance label is exported.')


ABL_FIELDS = ('checkpoint run suffix recorded_seed suffix_seed_mismatch family config_arm budget '
              'label_fraction epochs reference reference_candidates part metric absolute_mean reference_mean '
              'delta ci_low ci_high n reference_n ci_unit thin_pool status reason reporter_reason cap_flag '
              'promotion_eligible data_source reference_data_source header reference_header').split()
FOLD_FIELDS = ('checkpoint fold training_budget row_type arm reference_arm run reference metric absolute_mean '
               'reference_mean delta n_images n_groups total_images test_batches status reason data_source '
               'reference_data_source header').split()


def write_csv(path, rows, fields):
    with path.open('x', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)  # Python float repr: no formatting/rounding of API values
    with path.open(newline='', encoding='utf-8') as fh:
        exported = list(csv.DictReader(fh))
    assert len(exported) == len(rows) > 0
    assert Counter(r['status'] for r in exported) == Counter(r['status'] for r in rows)
    for original, saved in zip(rows, exported):
        for key in ('delta', 'ci_low', 'ci_high', 'absolute_mean', 'reference_mean'):
            if key in original:
                assert float(saved[key]) == original[key], (path, key)


def main():
    OUT.mkdir(exist_ok=True)
    targets = [OUT / n for n in ('ablations.csv', 'folds.csv', 'auxiliary_coverage.json')]
    if any(p.exists() for p in targets):
        raise SystemExit('Refusing to overwrite existing auxiliary exports: ' + ', '.join(map(str, targets)))
    all_ab, ab_cov = [], {}
    for ckpt in ('best', 'final'):
        rows, ab_cov[ckpt] = wheat(ckpt)
        all_ab.extend(rows)
    fold_rows, fold_cov = folds()
    assert all_ab and fold_rows
    assert any(r['status'] == 'estimable' for r in all_ab)
    assert any(r['status'] == 'estimable' for r in fold_rows)
    assert all(r['status'] in STATUSES for r in all_ab + fold_rows)
    assert all(not r['promotion_eligible'] for r in all_ab)
    assert any(r['cap_flag'] and r['suffix'] == 's1t1' for r in all_ab)
    assert all('ci_low' not in r and 'ci_high' not in r for r in fold_rows)
    assert 'torch' not in sys.modules and 'train' not in sys.modules
    for path, digest in INPUTS.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, f'Input changed: {path}'
    coverage = dict(
        data_root=str(D4), output_directory=str(OUT), interpreter=sys.executable, cpu_only=True,
        training_called=False, inference_called=False, input_hashes_unchanged=True,
        data_sources=INPUTS, ablations=ab_cov, lobo=fold_cov,
        total_rows=dict(ablations=len(all_ab), folds=len(fold_rows)),
        status_counts=dict(ablations=counts(all_ab), folds=counts(fold_rows)),
        api_provenance=dict(ablations=['ablation_report.dirs', 'ablation_report.cfg',
                                      'ablation_report.ref_for', 'ablation_report.pair',
                                      'ablation_report.src_leg', 'ablation_report.selfcheck'],
                            folds=['lobo_report.name', 'lobo_report.imgs', 'lobo_report.vals'],
                            admission=['gate.quotable', 'gate.gvals', 'gate.REC', 'gate.REC_BY_LOG']),
        explanation='Exports read existing configs, JSON evaluations and gate-admitted DONE ledgers only. '
                    'Gate environment bindings precede imports and explicit gate/reporter reloads for each '
                    'convention. Run-family names are unchanged; config_arm separately preserves the stored '
                    'recipe arm. Recorded config.seed, not the suffix, selects the equal-n_groups/equal-epochs '
                    'hiermix reference. Suffix discrepancies remain visible and do not create independent seeds. '
                    'Wheat test delta/95% CI/n come unrounded from ablation_report.pair (group-paired bootstrap, '
                    'NB=5000, seed=13). Source deltas use admitted aggregate source legs, with image n, '
                    'no per-image pairing or CI; input aggregate precision is not increased. Each LOBO fold '
                    'tests one batch, validated from admitted image group IDs. LOBO has absolute image means '
                    'and paired shared-image mean differences only, with contributing images/groups. '
                    'Missing and structural-no-head rows remain explicit; zero status counts are printed too. '
                    'hiermixD_s1t1 is excluded from the capped descriptive tally and cannot be promoted. '
                    'No ablation cell enters the pre-registered primary criterion. Only the three new evidence '
                    'exports are written; existing exports and all original inputs are never overwritten.')
    write_csv(targets[0], all_ab, ABL_FIELDS)
    write_csv(targets[1], fold_rows, FOLD_FIELDS)
    with targets[2].open('x', encoding='utf-8') as fh:
        json.dump(coverage, fh, indent=2, allow_nan=False)
        fh.write('\n')
    assert json.loads(targets[2].read_text())['total_rows'] == coverage['total_rows']
    for path in targets:
        assert path.stat().st_size > 0
        print(f'{path}: {path.stat().st_size} bytes')
    print(json.dumps(dict(total_rows=coverage['total_rows'], status_counts=coverage['status_counts'],
                         ablation_selfchecks={k: v['selfcheck'] for k, v in ab_cov.items()}), indent=2))


if __name__ == '__main__':
    main()
