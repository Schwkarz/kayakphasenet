#!/usr/bin/env python3
"""Independent audit for one GPU-FP32 four-person label-budget run."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
sys.path.insert(0, str(ROOT / 'src/main/common_four_deterministic'))
from common_four import EXCLUDED, INCLUDED, MANIFEST, metrics, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    required = [
        'config.yaml', 'command.txt', 'git_commit.txt', 'environment.txt',
        'metrics.json', 'metrics.csv', 'train.log', 'summary.md',
        'checkpoints/best_val.pt', 'checkpoints/last.pt',
        'predictions/test_predictions.npz', 'predictions/test_predictions.csv',
        'figures/data/training_curve.csv', 'figures/data/confusion_matrix.csv',
        'artifacts/per_class_metrics.csv', 'artifacts/data_checks.json',
        'artifacts/code_hashes.json', 'artifacts/label_budget_contract.json',
        'artifacts/code_snapshot/run_label_budget.py',
        'artifacts/code_snapshot/protocol.yaml',
    ]
    missing = [name for name in required if not (run / name).is_file()]
    assert not missing, missing

    config = yaml.safe_load((run / 'config.yaml').read_text())
    result = json.loads((run / 'metrics.json').read_text())
    contract = json.loads((run / 'artifacts/label_budget_contract.json').read_text())
    assert result['status'] == 'completed'
    assert result['experiment'] in ['E0', 'E2', 'APRETRAIN']
    assert result['label_fraction'] in [.25, .5, 1.]
    assert result['test_athlete'] in INCLUDED
    assert set(result['outer_train']) == set(INCLUDED) - {result['test_athlete']}
    assert not (set(result['outer_train'] + [result['test_athlete']]) & set(EXCLUDED))
    assert result['manifest_sha256'] == sha(MANIFEST)
    assert result['precision'] == 'GPU_FP32_TF32_disabled'
    assert result['protocol_version'] == 'label-budget-v1-20260914'
    assert result['july_used'] is False
    assert config['execution_device'] == 'cuda:0'
    assert config['outer_test_budget_fraction'] == 1.0
    assert config['inner_validation_budget_fraction'] == result['label_fraction']
    assert config['july_used'] is False
    assert contract['outer_test_full'] is True
    assert contract['fraction'] == result['label_fraction']
    assert contract['outer_test'] == result['test_athlete']

    with np.load(run / 'predictions/test_predictions.npz') as data:
        recomputed = metrics(data['labels'], data['predictions'])
        test_valid = int((data['labels'] >= 0).sum())
    for key in ['accuracy', 'balanced_accuracy', 'macro_f1', 'micro_f1', 'weighted_f1']:
        assert abs(recomputed[key] - result[key]) < 1e-12, (key, recomputed[key], result[key])
    assert test_valid == result['valid_evaluated_samples']

    calls = result['data_call_audit']
    outer_eval = [x for x in calls if x['person'] == result['test_athlete'] and x['role'] == 'eval']
    assert len(outer_eval) == 1 and outer_eval[0]['full_outer_test'] is True
    assert outer_eval[0]['original_windows'] == outer_eval[0]['kept_windows']
    if result['label_fraction'] < 1:
        budget_calls = [x for x in calls if not x['full_outer_test']]
        assert budget_calls and all(x['kept_windows'] < x['original_windows'] for x in budget_calls)

    rows = list(csv.DictReader((run / 'metrics.csv').open()))
    assert rows
    for row in rows:
        assert int(float(row['train_window_exposures'])) > 0
        assert int(float(row['unique_train_windows'])) > 0
        if result['label_fraction'] < 1:
            assert float(row['repeat_factor']) > 1.0
        else:
            assert abs(float(row['repeat_factor']) - 1.0) < 1e-12

    checkpoint = torch.load(run / 'checkpoints/last.pt', map_location='cpu', weights_only=False)
    for key in ['model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict',
                'rng_state', 'normalization', 'class_counts', 'class_weights',
                'global_step', 'label_fraction', 'train_window_exposures_per_reference_epoch']:
        assert key in checkpoint, key
    assert checkpoint['label_fraction'] == result['label_fraction']

    prediction_rows = sum(1 for _ in csv.DictReader((run / 'predictions/test_predictions.csv').open()))
    assert prediction_rows == result['support']
    payload = dict(
        status='passed', run_id=result['run_id'], experiment=result['experiment'],
        fraction=result['label_fraction'], seed=result['seed'],
        test_athlete=result['test_athlete'], macro_f1=result['macro_f1'],
        micro_f1=result['micro_f1'], required_files=len(required),
        prediction_rows=prediction_rows, metric_recompute='exact',
        outer_test_full=True, excluded_absent=True, july_used=False,
        protocol_sha256=config['protocol_sha256'],
        runner_snapshot_sha256=sha(run / 'artifacts/code_snapshot/run_label_budget.py'),
    )
    (run / 'artifacts/audit.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == '__main__':
    main()
