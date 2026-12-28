#!/usr/bin/env python3
"""Final cohort-level audit for the 108-run label-budget delivery."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import statistics

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
EXPERIMENTS = ['E0', 'E2', 'APRETRAIN']
FRACTIONS = [.25, .5, 1.]
SEEDS = [42, 43, 44]
PEOPLE = ['甲', '乙', '丙', '丁']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rows(path):
    return list(csv.DictReader(Path(path).open()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--schedule', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--excluded-pilot-schedule', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    schedule = json.loads(args.schedule.read_text())
    pilot = json.loads(args.excluded_pilot_schedule.read_text())
    assert schedule['status'] == 'completed' and len(schedule['completed']) == 108
    assert pilot['status'] == 'needs_attention' and len(pilot['completed']) == 4
    assert all(x['status'] == 'failed' for x in pilot['completed'])
    formal_ids = {x['run_id'] for x in schedule['completed']}
    pilot_ids = {x['run_id'] for x in pilot['completed']}
    assert formal_ids.isdisjoint(pilot_ids)
    expected = {(e, f, seed, person) for e in EXPERIMENTS for f in FRACTIONS
                for seed in SEEDS for person in PEOPLE}
    found = {(x['experiment'], x['fraction'], x['seed'], x['subject']) for x in schedule['completed']}
    assert found == expected
    assert all(x['status'] == 'completed' and x['exit_code'] == 0 and
               x['audit_exit_code'] == 0 for x in schedule['completed'])

    protocol_hashes = set()
    runner_hashes = set()
    recomputed_groups = defaultdict(list)
    required_run_files = [
        'config.yaml', 'metrics.json', 'metrics.csv', 'train.log', 'summary.md',
        'checkpoints/best_val.pt', 'checkpoints/last.pt',
        'predictions/test_predictions.npz', 'predictions/test_predictions.csv',
        'artifacts/audit.json', 'artifacts/temporal_metrics.json',
        'artifacts/label_budget_contract.json',
    ]
    for entry in schedule['completed']:
        run = ROOT / 'runs' / entry['run_id']
        missing = [name for name in required_run_files if not (run / name).is_file()]
        assert not missing, (run, missing)
        result = json.loads((run / 'metrics.json').read_text())
        audit = json.loads((run / 'artifacts/audit.json').read_text())
        temporal = json.loads((run / 'artifacts/temporal_metrics.json').read_text())
        assert audit['status'] == 'passed' and audit['outer_test_full'] is True
        assert audit['july_used'] is False and result['july_used'] is False
        assert temporal['valid_samples'] == result['support']
        assert abs(temporal['point']['macro_f1'] - result['macro_f1']) < 1e-12
        protocol_hashes.add(audit['protocol_sha256'])
        runner_hashes.add(audit['runner_snapshot_sha256'])
        recomputed_groups[(result['experiment'], result['label_fraction'], result['seed'])].append(result['macro_f1'])
    assert protocol_hashes == {schedule['protocol_sha256']}
    assert len(runner_hashes) == 1

    main_results = rows(args.results / 'main_results.csv')
    assert len(main_results) == 9
    for row in main_results:
        experiment = row['experiment']
        fraction = float(row['fraction'])
        seed_means = [statistics.mean(recomputed_groups[(experiment, fraction, seed)]) for seed in SEEDS]
        assert abs(float(row['subject_equal_macro_f1_mean']) - statistics.mean(seed_means)) < 1e-12
        assert abs(float(row['subject_equal_macro_f1_seed_sd']) - statistics.stdev(seed_means)) < 1e-12

    paired = rows(args.results / 'paired_summary.csv')
    assert len(paired) == 8
    required_results = [
        'summary.json', 'per_run_results.csv', 'per_seed_results.csv', 'main_results.csv',
        'per_subject_results.csv', 'paired_results.csv', 'paired_summary.csv',
        'label_efficiency_auc.csv', 'label_efficiency_auc_summary.csv',
        'figures/data/label_efficiency_curve.csv',
        'figures/label_efficiency_curve.png', 'figures/label_efficiency_curve.pdf',
    ]
    missing = [name for name in required_results if not (args.results / name).is_file()]
    assert not missing, missing
    assert all((args.results / name).stat().st_size > 0 for name in required_results)

    registry = rows(ROOT / 'experiments/experiment_registry.csv')
    registry_index = {x['run_id']: x for x in registry}
    assert formal_ids <= set(registry_index)
    assert all(registry_index[run_id]['status'] == 'completed' for run_id in formal_ids)
    assert all(registry_index[run_id]['status'] == 'failed' for run_id in pilot_ids)

    files_to_hash = [args.schedule, args.excluded_pilot_schedule,
                     ROOT / 'configs/label_budget_20260914/protocol.yaml',
                     ROOT / 'src/main/label_budget_20260914/run_label_budget.py',
                     ROOT / 'scripts/train/launch_label_budget_20260914.py',
                     ROOT / 'scripts/eval/audit_label_budget_20260914.py',
                     ROOT / 'scripts/eval/finalize_label_budget_20260914.py',
                     ROOT / 'scripts/aggregate/aggregate_label_budget_20260914.py']
    files_to_hash += [args.results / name for name in required_results]
    hashes = {str(path): sha(path) for path in files_to_hash}
    payload = dict(
        status='passed', formal_runs=108, formal_failures=0,
        excluded_pilot_runs=4, pilot_exclusion_reason='audit protocol-version assertion typo',
        expected_cells=len(expected), protocol_sha256=next(iter(protocol_hashes)),
        runner_snapshot_sha256=next(iter(runner_hashes)), july_used=False,
        all_outer_tests_full=True, all_temporal_metrics_recomputed=True,
        registry_formal_completed=True, registry_pilot_failed_preserved=True,
        result_files=len(required_results), hashes_file=str(args.output / 'sha256.json'),
    )
    (args.output / 'audit.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    (args.output / 'sha256.json').write_text(json.dumps(hashes, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == '__main__':
    main()
