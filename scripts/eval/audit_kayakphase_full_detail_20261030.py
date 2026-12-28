"""CPU-only saved-artifact checks for the source-only detail control."""
from pathlib import Path
import csv
import importlib.util
import json
import math
import sys
import numpy as np

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
EXP = ROOT / 'experiments/kayakphase_full_detail/20261030_source_only'
SPEC = importlib.util.spec_from_file_location('full_detail_shared_audit', ROOT / 'scripts/eval/audit_kayakphase_full_improve_20261030.py')
A = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = A
SPEC.loader.exec_module(A)


def main():
    audit = A.Audit(ROOT, EXP)
    audit.protocol_file = ROOT / 'configs/kayakphase_full_detail_20261030/protocol.yaml'
    audit.p = A.read(audit.protocol_file)
    p = audit.p
    audit.prefix = p['run_prefix']
    summary = A.read(EXP / 'summary.json')
    freeze = A.read(EXP / 'source_extension_frozen.json')
    A.check(summary['status'] == 'completed_source_only' and not summary['current_outer_labels_parsed']
            and summary['no_final_refit'], 'source-only summary')
    A.check(A.sha(EXP / 'source_extension_frozen.json') == summary['source_extension_frozen_sha256'], 'source freeze hash')
    A.check(A.sha(audit.protocol_file) == freeze['configuration_sha256'] and not freeze['current_outer_access_exists'], 'config frozen before source experiment')
    for path, digest in freeze['sources'].items():
        A.check(A.sha(path) == digest, 'frozen source file: ' + path)
    for record in freeze['based_on_completed_source_results']:
        path = ROOT / 'runs' / record['run_id'] / 'metrics.json'
        A.check(A.sha(path) == record['metrics_sha256'], 'selection basis hash')
        A.check(not A.read(path)['outer_test_evaluated'], 'source-only selection basis')
    A.check(A.sha(audit.common.MANIFEST) == p['manifest_sha256'], 'data manifest')
    rows = {r['athlete_id']: r for r in audit.common.manifest()['sessions']}
    audit.data = {role: {person: audit.common.data_for(rows[person], role, False)
                         for person in p['source_people']} for role in ['train', 'eval']}
    c = next(x for x in p['candidates'] if x['name'] == 'detail_plain')
    out = ROOT / 'runs' / summary['result']['run_id']
    audit.completeness(out, c, 42, 'source_selection')
    A.check(not (out / 'predictions/test_predictions.npz').exists(), 'no outer predictions')
    fits = A.read(out / 'artifacts/inner_results.json')
    metrics = A.read(out / 'metrics.json')
    A.close(metrics['inner'], fits, 'inner result copies')
    old = A.read(ROOT / 'runs' / p['reference_source_run'] / 'artifacts/inner_results.json')
    A.check([r['validation_person'] for r in fits] == p['source_people'], 'fold order')
    for fit, reference in zip(fits, old):
        val = fit['validation_person']
        audit.curves(fit, c, 42)
        for field in ['train_people', 'validation_person', 'labeled_windows', 'steps_per_epoch',
                      'base_initial_state_sha256', 'initial_supervised_logits_sha256']:
            A.check(fit[field] == reference[field], 'matched original source: ' + field)
        best, best_epoch, stale = -1., 0, 0
        for r in fit['curves']:
            if r['val_macro_f1'] > best + 1e-6:
                best, best_epoch, stale = r['val_macro_f1'], r['epoch'], 0
            else:
                stale += 1
            A.check(stale < p['source_patience'] or r['epoch'] == fit['epochs_ran'], 'early stop boundary')
        A.check(stale >= p['source_patience'] or fit['epochs_ran'] == p['max_source_epochs'], 'stop criterion')
        A.check(fit['best_epoch'] == best_epoch, 'best epoch')
        A.close(fit['best_macro_f1'], best, 'best score')
        for kind, epoch in [('best', best_epoch), ('last', fit['epochs_ran'])]:
            z = audit.checkpoint(out / 'checkpoints' / ('inner_' + A.SLUG[val] + '_' + kind + '.pt'), c, 42,
                                 fit['train_people'], val, epoch, epoch * fit['steps_per_epoch'])
            A.close(z['metric']['macro_f1'], fit['curves'][epoch - 1]['val_macro_f1'], 'checkpoint metric')
        with np.load(out / 'predictions' / ('inner_' + A.SLUG[val] + '_best.npz')) as z:
            A.check(np.array_equal(z['labels'], audit.data['eval'][val]['y'])
                    and np.array_equal(z['timestamp_ms'], audit.data['eval'][val]['t']), 'source support')
            A.check(np.array_equal(z['predictions'], z['probabilities'].argmax(-1)), 'argmax')
            A.close(A.points(z['labels'], z['predictions'])['macro_f1'], best, 'recomputed source metric')
    score = float(np.mean([r['best_macro_f1'] for r in fits]))
    epoch = max(1, int(math.floor(np.median([r['best_epoch'] for r in fits]) + .5)))
    A.close(score, summary['result']['score'], 'mean score')
    A.check(epoch == summary['result']['refit_epochs'], 'median epoch')
    A.check(A.sha(out / 'checkpoints/last.pt') == A.sha(fits[-1]['last_checkpoint']), 'last source-only checkpoint role')
    best_fit = max(fits, key=lambda r: r['best_macro_f1'])
    A.check(A.sha(out / 'checkpoints/best_val.pt') == A.sha(best_fit['best_checkpoint']), 'best_val role')
    audit.check_csv_curves(out, [r for fit in fits for r in fit['curves']])
    with (ROOT / 'experiments/experiment_registry.csv').open(encoding='utf-8-sig') as f:
        entries = [r for r in csv.DictReader(f) if r['run_id'] == out.name]
    A.check(entries and entries[-1]['status'] == 'completed_source_only', 'registry status')
    result = dict(status='passed', run_id=out.name, source_score=score, median_best_epoch=epoch,
                  source_predictions_recomputed=True, source_splits_and_full_labels_verified=True,
                  original_base_initialization_and_first_logits_exact=True,
                  no_unlabeled_updates=True, no_outer_predictions=True,
                  source_hashes_snapshots_verified=audit.sources_verified,
                  checkpoint_optimizer_scheduler_rng_verified=True, source_curves_and_early_stopping_verified=True,
                  scope='Source-only extension audit; no Liu labels loaded and no model inference')
    (EXP / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
