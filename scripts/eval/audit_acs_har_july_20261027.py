"""Audit saved July-source training, strict person isolation, and paired selection."""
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
ap.add_argument('--experiment', type=Path, required=True)
args = ap.parse_args()
spec = importlib.util.spec_from_file_location('july_audit_common', ROOT / 'src/main/common_four_deterministic/common_four.py')
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
summary = json.loads((args.experiment / 'summary.json').read_text())
selection = json.loads((args.experiment / 'model_selection_frozen_before_test.json').read_text())
paired = json.loads((args.experiment / 'paired_epoch_selection.json').read_text())
sources = json.loads((args.experiment / 'july_sources.json').read_text())
assert {r['person'] for r in sources} == {'乙', '丙', '丁'}
assert sum(r['evaluation_window_seconds'] for r in sources) == 1876
for r in sources:
    assert common.sha(Path(r['raw_path'])) == r['raw_sha256']
    assert r['phase_labels_present'] is False
    slug = {'乙': 'p02', '丙': 'p03', '丁': 'p04'}[r['person']]
    with np.load(args.experiment / 'data_cache' / (slug + '_july.npz')) as z:
        assert set(z.files) == {'x', 't', 'start', 'sample_ids'}
        assert hashlib.sha256(z['x'].tobytes()).hexdigest() == r['training_window_sha256']
        assert z['x'].shape == (r['train_windows'], 6, 400)
        assert np.isfinite(z['x']).all()
        assert np.allclose(np.diff(z['t'], axis=1), 10., atol=.001)
        assert np.all(np.diff(z['sample_ids'], axis=1) == 1)

histories, metrics, saved_predictions = {}, {}, []
registry = list(csv.DictReader((ROOT / 'experiments/experiment_registry.csv').open(encoding='utf-8-sig')))
audits = []
for arm in ['source_only', 'plus_july']:
    run = ROOT / 'runs' / summary['runs'][arm]
    m = json.loads((run / 'metrics.json').read_text())
    metrics[arm] = m
    history = list(csv.DictReader((run / 'metrics.csv').open(encoding='utf-8-sig')))
    histories[arm] = history
    assert m['status'] == 'completed' and m['july_used'] == (arm == 'plus_july')
    assert m['outer_refit_epochs'] == paired['common_refit_epochs']
    assert int(np.median(m['selected_inner_epochs'])) == m['outer_refit_epochs']
    assert len(m['inner']) == 3
    assert all(row['val_loss'] for row in history if row['stage'] == 'inner')
    assert all(row['val_loss'] == '' for row in history if row['stage'] == 'outer_refit')
    assert all(np.isfinite(float(row['train_loss'])) for row in history)
    for record in m['inner'] + [m['refit']]:
        assert not set(record['train_people']) & {'甲', '戊', '己', record['validation_person']}
        normalization_people = {p['athlete'] for p in record['normalization']['source_files']}
        assert normalization_people == set(record['train_people'])
        actual_july = {p['person'] for p in record['july_sources']}
        assert actual_july == (set(record['train_people']) if arm == 'plus_july' else set())
        if arm == 'plus_july':
            assert all('/20260716/' in p['raw_path'] for p in record['july_sources'])
    for row in history:
        assert int(row['source_window_draws']) + int(row['july_window_draws']) > 0
        if arm == 'plus_july':
            assert int(row['source_window_draws']) == int(row['july_window_draws']) > 0
            assert float(row['pseudo_acceptance_july']) >= 0
        else:
            assert int(row['july_window_draws']) == 0
    for person in ['乙', '丙', '丁']:
        values = [r for r in history if r['inner_val'] == person]
        assert len(values) == 20
    if arm == 'plus_july':
        assert sum(float(r['pseudo_acceptance_july']) * int(r['july_window_draws']) for r in history) > 0
    with np.load(run / 'predictions/test_predictions.npz') as p:
        recalc = common.metrics(p['y_true'], p['y_pred'])
        assert np.allclose(p['probabilities'].sum(-1), 1, atol=1e-6)
        assert np.array_equal(p['probabilities'].argmax(-1), p['y_pred'])
        for key in ['macro_f1', 'balanced_accuracy', 'accuracy', 'support', 'confusion_matrix']:
            assert recalc[key] == m[key], key
        saved_predictions.append({k: p[k].copy() for k in ['y_true', 'timestamps_ms', 'sample_ids']})
    saved = torch.load(run / 'checkpoints/last.pt', map_location='cpu', weights_only=False)
    assert {'model_state_dict', 'ema_model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict',
            'rng_state', 'july_sources', 'labeled_input_sha256'} <= saved.keys()
    assert saved['july_train_people'] == (['乙', '丙', '丁'] if arm == 'plus_july' else [])
    assert saved['epoch'] == paired['common_refit_epochs']
    assert m['checkpoint_roundtrip_exact'] is True
    for source, info in json.loads((run / 'artifacts/source_hashes.json').read_text()).items():
        assert common.sha(Path(source)) == common.sha(Path(info['snapshot'])) == info['sha256']
    for path in ['checkpoints/best_val.pt', 'checkpoints/last.pt', 'metrics.csv', 'metrics.json',
                 'summary.md', 'train.log', 'environment.txt', 'config.yaml', 'git_commit.txt', 'command.txt',
                 'artifacts/test_embeddings.npz', 'predictions/test_predictions.csv',
                 'figures/data/confusion_matrix.csv', 'figures/data/per_class_metrics.json']:
        assert (run / path).is_file() and (run / path).stat().st_size, path
    assert any(r['run_id'] == run.name and r['status'] == 'completed' for r in registry)
    audits.append(dict(run_id=run.name, status='PASS', july_used=m['july_used'],
                       macro_f1=recalc['macro_f1'], source_person_isolation=True,
                       real_validation_losses=True, checkpoint_roundtrip_exact=True))
    del saved
for a, b in zip(metrics['source_only']['inner'] + [metrics['source_only']['refit']],
                metrics['plus_july']['inner'] + [metrics['plus_july']['refit']]):
    for key in ['initial_state_sha256', 'exposures_per_epoch', 'steps', 'normalization',
                'class_counts', 'class_weights', 'labeled_input_sha256']:
        assert a[key] == b[key], key
for i, detail in enumerate(paired['paired_details']):
    person = detail['validation_person']
    arrays = {arm: [float(row['val_macro_f1']) for row in histories[arm] if row['inner_val'] == person]
              for arm in histories}
    scores = np.mean(list(arrays.values()), axis=0)
    assert np.array_equal(scores, detail['paired_scores'])
    assert int(np.argmax(scores)) + 1 == detail['selected_epoch']
assert int(np.median(paired['paired_epochs'])) == paired['common_refit_epochs']
assert all(np.array_equal(saved_predictions[0][k], saved_predictions[1][k]) for k in saved_predictions[0])
result = dict(status='PASS', runs=audits, same_test_support=True,
              paired_labeled_inputs_initialization_steps_and_normalization=True,
              july_really_sampled_and_accepted=True, july_no_phase_labels=True,
              no_test_validation_people_across_dates=True, exclusions=['戊', '己'],
              paired_epoch_selection_recomputed=True, raw_july_sources_verified=3,
              common_refit_epochs=paired['common_refit_epochs'])
(args.experiment / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(result, ensure_ascii=False))
