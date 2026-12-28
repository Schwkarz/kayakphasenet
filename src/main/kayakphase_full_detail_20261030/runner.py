"""Source-only architecture control; no outer-test path is called."""
from __future__ import annotations
import datetime as dt
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
HERE = Path(__file__).resolve().parent
PROTOCOL = ROOT / 'configs/kayakphase_full_detail_20261030/protocol.yaml'
P = json.loads(PROTOCOL.read_text())
PREFIX = P['run_prefix']
EXP = ROOT / 'experiments/kayakphase_full_detail/20261030_source_only'
OLD = ROOT / 'src/main/kayakphase_full_improve_20261030'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '2'
    assert P['outer_evaluation_enabled'] is False and P['confirmation_seeds'] == []
    assert not EXP.exists()
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.free,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    selected = next(row for row in gpu.splitlines() if row.split(',')[0].strip() == '2')
    values = [part.strip() for part in selected.split(',')]
    assert int(values[3]) >= P['minimum_free_gpu_mib'] and int(values[4]) <= 10, selected
    # Import the immutable implementation in an independent interpreter.
    sys.path.insert(0, str(OLD))
    spec = importlib.util.spec_from_file_location('frozen_full_label_runner_for_detail', OLD / 'runner.py')
    R = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = R
    spec.loader.exec_module(R)
    import numpy as np
    import torch
    original_sources = R.source_files()
    pre_dir = ROOT / 'runs' / P['preflight_reference']
    pre = json.loads((pre_dir / 'metrics.json').read_text())
    snapshots = json.loads((pre_dir / 'artifacts/source_hashes.json').read_text())
    assert pre['status'] == 'passed' and pre['zero_raw_branch_logits_exact']
    for path in [OLD / 'runner.py', OLD / 'components.py', ROOT / 'configs/kayakphase_full_improve_20261030/protocol.yaml']:
        assert R.common.sha(path) == snapshots[str(path)]['sha256']
        assert R.common.sha(snapshots[str(path)]['snapshot']) == snapshots[str(path)]['sha256']
    basis = []
    for run, score in zip(P['extension_basis_source_runs'], P['extension_basis_source_scores']):
        path = ROOT / 'runs' / run / 'metrics.json'
        rec = json.loads(path.read_text())
        assert rec['status'] == 'completed_source_only' and not rec['outer_test_evaluated']
        assert abs(rec['score'] - score) < 1e-12
        basis.append(dict(run_id=run, score=rec['score'], metrics_sha256=R.common.sha(path)))
    # Ensure this source extension really starts before the main current test read.
    assert not (ROOT / 'experiments/kayakphase_full_improve/20261030_full_label/outer_access.json').exists()
    files = list(dict.fromkeys(original_sources + [HERE / 'runner.py', HERE / 'README.md', PROTOCOL]))
    R.P = P
    R.PREFIX = PREFIX
    R.PROTOCOL = PROTOCOL
    R.HERE = HERE
    R.EXP = EXP
    R.source_files = lambda: files
    EXP.mkdir(parents=True, exist_ok=False)
    R.dump(EXP / 'source_extension_frozen.json', dict(
        frozen_at=R.now(), purpose=P['purpose'], configuration_sha256=R.common.sha(PROTOCOL),
        sources={str(path): R.common.sha(path) for path in files},
        based_on_completed_source_results=basis, current_outer_access_exists=False,
        inherited_preflight=dict(run_id=pre_dir.name, metrics_sha256=R.common.sha(pre_dir / 'metrics.json'),
                                implementation_hashes_verified=True),
        gpu_check=gpu, actual_physical_gpu=2, outer_evaluation_enabled=False))
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(P['gpu_allocator_limit_mib'] * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    R.H.set_determinism(42)
    candidate = next(c for c in P['candidates'] if c['name'] == 'detail_plain')
    out = ROOT / 'runs' / (PREFIX + '_source_detail_plain_seed42')
    try:
        R.setup(out, candidate, 42, 'source_selection')
        R.dump(out / 'artifacts/source_extension_frozen.json', json.loads((EXP / 'source_extension_frozen.json').read_text()))
        R.dump(out / 'artifacts/preflight_reference.json', dict(run_id=pre_dir.name, metrics_sha256=R.common.sha(pre_dir / 'metrics.json'),
                                                             verified_unchanged_implementation=True))
        rows, data = R.source_data()
        assert set(data['train']) == {'乙', '丙', '丁'} and set(data['eval']) == {'乙', '丙', '丁'}
        history, inner = [], []
        for val in P['source_people']:
            fit = R.fit(out, candidate, 42, data, [p for p in P['source_people'] if p != val], val,
                        P['max_source_epochs'], None, history, True)
            inner.append(fit)
            R.dump(out / 'artifacts/inner_results.json', inner)
        score = float(np.mean([r['best_macro_f1'] for r in inner]))
        epochs = max(1, int(math.floor(np.median([r['best_epoch'] for r in inner]) + .5)))
        best = max(inner, key=lambda r: r['best_macro_f1'])
        shutil.copy2(best['best_checkpoint'], out / 'checkpoints/best_val.pt')
        result = dict(candidate=candidate['name'], score=score, refit_epochs=epochs,
                      per_person={r['validation_person']: r['best_macro_f1'] for r in inner},
                      inner_best_epochs=[r['best_epoch'] for r in inner], run_id=out.name)
        R.dump(out / 'metrics.json', dict(status='completed_source_only', **result, inner=inner, outer_test_evaluated=False,
                                         scope='source-only extension after three completed original candidates'))
        R.registry(out, 'completed_source_only', dict(result, source_score=score))
        (out / 'summary.md').write_text(
            f'# Source-only detail_plain\n\nStatus: completed_source_only.\n\n'
            f'- Full source labels; Chen/Hu/Li inner folds; seed42; detail branch, lr1e-3, no EMA/SSL.\n'
            f'- Mean best Macro-F1 {score:.8f}; median best epoch {epochs}; best epochs {result["inner_best_epochs"]}.\n'
            f'- No Liu arrays/evaluation or final refit. Selection was appended using prior source results.\n'
            f'- last.pt is final source fold last state; best_val.pt is seed42 source inner best.\n')
        reference_path = ROOT / 'runs' / P['reference_source_run'] / 'metrics.json'
        reference = json.loads(reference_path.read_text())
        comparison = [dict(candidate='original', score=reference['score'], refit_epochs=reference['refit_epochs'],
                           run_id=P['reference_source_run'], training_reused=True),
                      dict(candidate='detail_plain', score=score, refit_epochs=epochs, run_id=out.name, training_reused=False)]
        R.H.write_csv(EXP / 'source_candidates.csv', comparison)
        R.dump(EXP / 'source_candidates.json', comparison)
        R.dump(EXP / 'summary.json', dict(status='completed_source_only', completed_at=R.now(), protocol=P,
                                        result=result, comparison=comparison, current_outer_labels_parsed=False,
                                        no_final_refit=True, source_extension_frozen_sha256=R.common.sha(EXP / 'source_extension_frozen.json')))
        R.log(out, dict(event='source_extension_complete', **result))
    except BaseException:
        failure = dict(status='failed', traceback=traceback.format_exc(), time=R.now())
        R.dump(EXP / 'failure.json', failure)
        if out.is_dir():
            R.dump(out / 'failure.json', failure)
            (out / 'summary.md').write_text('# Failed source-only detail control\n\n' + failure['traceback'])
            R.registry(out, 'failed', dict(candidate=candidate['name'], seed=42))
        raise


if __name__ == '__main__':
    main()
