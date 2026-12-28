"""Independent audit from saved pilot predictions and source snapshots."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
ap = argparse.ArgumentParser()
ap.add_argument('--comparison', required=True, type=Path)
args = ap.parse_args()
spec = importlib.util.spec_from_file_location('audit_common_four', ROOT / 'src/main/common_four_deterministic/common_four.py')
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
rows = list(csv.DictReader(args.comparison.open(encoding='utf-8-sig')))
audits = []
payloads = []
for row in rows:
    run = ROOT / 'runs' / row['run_id']
    required = ['config.yaml', 'command.txt', 'git_commit.txt', 'environment.txt', 'metrics.json',
                'metrics.csv', 'train.log', 'summary.md', 'checkpoints/last.pt', 'checkpoints/best_val.pt',
                'predictions/test_predictions.csv', 'predictions/test_predictions.npz',
                'artifacts/test_embeddings.npz', 'figures/training_curve.png', 'figures/training_curve.pdf',
                'figures/confusion_matrix.png', 'figures/data/confusion_matrix.csv']
    assert all((run / p).is_file() and (run / p).stat().st_size for p in required)
    metric = json.loads((run / 'metrics.json').read_text())
    assert metric['status'] == 'completed' and metric['july_used'] is False
    with np.load(run / 'predictions/test_predictions.npz') as p:
        recomputed = common.metrics(p['y_true'], p['y_pred'])
        assert np.array_equal(p['probabilities'].argmax(-1), p['y_pred'])
        assert np.allclose(p['probabilities'].sum(-1), 1, atol=1e-6)
        assert len(np.unique(p['timestamps_ms'])) == p['timestamps_ms'].size
        payloads.append({k: p[k].copy() for k in ['y_true', 'timestamps_ms', 'sample_ids']})
    for k in ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'support', 'confusion_matrix']:
        assert recomputed[k] == metric[k], k
    history = list(csv.DictReader((run / 'metrics.csv').open(encoding='utf-8-sig')))
    assert all(v['val_loss'] != '' for v in history if v['stage'] == 'inner')
    assert all(v['val_loss'] == '' for v in history if v['stage'] == 'outer_refit')
    assert all(np.isfinite(float(v['train_loss'])) for v in history)
    for record in metric['inner']:
        assert '甲' not in record['train_people'] and '甲' != record['validation_person']
        assert record['validation_person'] not in record['train_people']
        names = [Path(v['path']) for v in record['normalization']['source_files']]
        assert len(names) == 2
    assert len(metric['inner']) == 3
    assert int(np.median(metric['selected_inner_epochs'])) == metric['outer_refit_epochs']
    saved = torch.load(run / 'checkpoints/last.pt', map_location='cpu', weights_only=False)
    assert {'model_state_dict', 'ema_model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict',
            'epoch', 'global_step', 'metric', 'config', 'rng_state'} <= saved.keys()
    assert saved['train_people'] == ['乙', '丙', '丁'] and saved['validation_person'] is None
    hashes = json.loads((run / 'artifacts/source_hashes.json').read_text())
    for source, info in hashes.items():
        digest = hashlib.sha256(Path(info['snapshot']).read_bytes()).hexdigest()
        assert digest == info['sha256'], source
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == digest, source
    registry = list(csv.DictReader((ROOT / 'experiments/experiment_registry.csv').open()))
    assert any(r['run_id'] == run.name and r['status'] == 'completed' for r in registry)
    audits.append(dict(run_id=run.name, status='PASS', macro_f1=recomputed['macro_f1'],
                       prediction_metrics_exact=True, snapshots_verified=len(hashes),
                       inner_validation_loss_complete=True, person_isolation=True,
                       checkpoint_state_complete=True, required_files=len(required)))
assert all(np.array_equal(payloads[0][k], payloads[1][k]) for k in payloads[0])
selection = json.loads((args.comparison.parent / 'model_selection_frozen_before_test.json').read_text())
assert set(selection) == {'supervised', 'acs_har'}
for i in range(3):
    a, b = selection['supervised']['inner'][i], selection['acs_har']['inner'][i]
    assert a['initial_state_sha256'] == b['initial_state_sha256']
    assert a['exposures_per_epoch'] == b['exposures_per_epoch']
result = dict(status='PASS', runs=audits, same_test_support=True,
              source_only_model_selection=True, paired_initialization_and_exposure=True)
(args.comparison.parent / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(result, ensure_ascii=False))
