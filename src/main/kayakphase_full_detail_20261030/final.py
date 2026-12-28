"""Conditional three-seed refits; explicit post-freeze release before Liu access.

This file reuses immutable original components/runner in a separate interpreter.
It never modifies the source-only protocol or run.  --action fit stops at frozen
models; --action evaluate requires the release gate; --action all waits for it.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
HERE = Path(__file__).resolve().parent
OLD = ROOT / 'src/main/kayakphase_full_improve_20261030'
PROTOCOL = ROOT / 'configs/kayakphase_full_detail_20261030/final_protocol.yaml'
EXP = ROOT / 'experiments/kayakphase_full_detail/20261030_final'
P = json.loads(PROTOCOL.read_text())
PREFIX = P['run_prefix']


def initialize():
    assert P['status'] == 'frozen_before_results'
    assert isinstance(P['combined_selection_sha256'], str) and len(P['combined_selection_sha256']) == 64
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(P['physical_gpu']) == '2'
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.free,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    row = next(r for r in gpu.splitlines() if r.split(',')[0].strip() == '2')
    fields = [f.strip() for f in row.split(',')]
    assert int(fields[3]) >= P['minimum_free_gpu_mib'] and int(fields[4]) <= 10, row
    sys.path.insert(0, str(OLD))
    spec = importlib.util.spec_from_file_location('detail_final_frozen_runner', OLD / 'runner.py')
    R = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = R
    spec.loader.exec_module(R)
    import torch
    original_files = R.source_files()
    pre = ROOT / 'runs' / P['preflight_reference']
    old_sources = json.loads((pre / 'artifacts/source_hashes.json').read_text())
    for path in [OLD / 'runner.py', OLD / 'components.py', ROOT / 'configs/kayakphase_full_improve_20261030/protocol.yaml']:
        assert R.common.sha(path) == old_sources[str(path)]['sha256']
    combined_path = Path(P['combined_selection_path'])
    assert R.common.sha(combined_path) == P['combined_selection_sha256']
    combined = json.loads(combined_path.read_text())
    primary = combined.get('global_primary', combined.get('winner', combined.get('primary')))
    if isinstance(primary, dict):
        primary = primary.get('candidate', primary.get('name'))
    assert primary == 'detail_plain', 'detail_plain must be the frozen global primary'
    source_summary = json.loads(Path(P['source_extension_summary']).read_text())
    assert source_summary['result']['refit_epochs'] == P['refit_epochs'] == 4
    assert json.loads(Path(P['source_extension_audit']).read_text())['status'] == 'passed'
    files = list(dict.fromkeys(original_files + [HERE / 'final.py', HERE / 'runner.py', HERE / 'README.md',
                                                PROTOCOL, ROOT / 'configs/kayakphase_full_detail_20261030/protocol.yaml',
                                                combined_path, Path(P['source_extension_summary']), Path(P['source_extension_audit'])]))
    R.P, R.HERE, R.PROTOCOL, R.PREFIX, R.EXP = P, HERE, PROTOCOL, PREFIX, EXP
    R.source_files = lambda: files
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(P['gpu_allocator_limit_mib'] * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    R.H.set_determinism(42)
    return R, files, gpu


def source_record(candidate):
    path = ROOT / 'runs' / P['source_run_map'][candidate] / 'metrics.json'
    record = json.loads(path.read_text())
    assert record['status'] == 'completed_source_only' and not record['outer_test_evaluated']
    return {k: record[k] for k in ['candidate', 'score', 'refit_epochs', 'per_person', 'inner_best_epochs', 'run_id']}


def fit(R, files, gpu):
    assert not EXP.exists()
    assert not (ROOT / 'experiments/kayakphase_full_improve/20261030_full_label/outer_access.json').exists(), 'main current Liu access already occurred'
    EXP.mkdir(parents=True, exist_ok=False)
    source = [source_record('original'), source_record('detail_plain')]
    candidates = {c['name']: c for c in P['candidates']}
    plan = [dict(candidate=candidates[name], seed=seed, epochs=4, role=role)
            for seed in P['confirmation_seeds']
            for name, role in [('detail_plain', 'selected'), ('original', 'matched_original')]]
    selection = dict(frozen_at=R.now(), source_candidates=source, winner=source[1], original=source[0], final_plan=plan,
                     prior_test_seen=True, current_outer_labels_parsed=False, source_only_selection=True,
                     protocol_sha256=R.common.sha(PROTOCOL), combined_selection_path=P['combined_selection_path'],
                     combined_selection_sha256=P['combined_selection_sha256'], source_run_map=P['source_run_map'])
    R.dump(EXP / 'selection_frozen_before_test.json', selection)
    R.dump(EXP / 'implementation_frozen.json', dict(frozen_at=R.now(), gpu_check=gpu,
           files={str(path): R.common.sha(path) for path in files}, combined_selection_sha256=P['combined_selection_sha256'],
           source_extension_audit_sha256=R.common.sha(P['source_extension_audit'])))
    rows, data = R.source_data()
    finals = []
    for item in plan:
        c, seed, role = item['candidate'], item['seed'], item['role']
        out = ROOT / 'runs' / (PREFIX + '_' + role + '_' + c['name'] + '_seed' + str(seed))
        R.setup(out, c, seed, role)
        source_out = ROOT / 'runs' / P['source_run_map'][c['name']]
        shutil.copy2(source_out / 'checkpoints/best_val.pt', out / 'checkpoints/best_val.pt')
        R.dump(out / 'artifacts/selection.json', selection)
        record = R.fit(out, c, seed, data, P['source_people'], None, 4, None, [], False)
        R.dump(out / 'artifacts/refit.json', record)
        R.dump(out / 'metrics.json', dict(status='refit_frozen_awaiting_outer_evaluation', run_id=out.name,
                                         candidate=c['name'], seed=seed, role=role, refit=record, outer_test_evaluated=False))
        (out / 'summary.md').write_text('# Final refit frozen\n\nAll four training epochs finished. Awaiting the explicit outer-evaluation release gate. No Liu evaluation in this run yet.\n')
        R.registry(out, 'refit_frozen_awaiting_outer_evaluation', dict(candidate=c['name'], seed=seed))
        finals.append(dict(**item, out=str(out), refit=record))
    frozen = dict(frozen_at=R.now(), selection_sha256=R.common.sha(EXP / 'selection_frozen_before_test.json'),
                  final_checkpoints={r['out']: R.common.sha(Path(r['out']) / 'checkpoints/last.pt') for r in finals},
                  outer_labels_parsed=False, combined_selection_sha256=P['combined_selection_sha256'])
    R.dump(EXP / 'all_final_models_frozen.json', frozen)
    R.dump(EXP / 'final_fit_records.json', finals)
    R.dump(EXP / 'summary.json', dict(status='awaiting_outer_evaluation_release', protocol=P, selection=selection,
           results=[], all_final_models_frozen_before_test=True, no_current_outer_access=True,
           final_freeze_sha256=R.common.sha(EXP / 'all_final_models_frozen.json')))
    R.log(None, dict(event='all_detail_final_models_frozen_waiting_for_release', fits=len(finals),
                     freeze=str(EXP / 'all_final_models_frozen.json'), release_gate=P['release_gate']))


def evaluate(R):
    import numpy as np
    import torch
    release_path = Path(P['release_gate'])
    release = json.loads(release_path.read_text())
    assert release['combined_selection_sha256'] == P['combined_selection_sha256']
    assert release['extra_final_freeze_sha256'] == R.common.sha(EXP / 'all_final_models_frozen.json')
    assert release['all_planned_models_frozen_before_current_test'] is True
    assert not (EXP / 'outer_access.json').exists()
    frozen = json.loads((EXP / 'all_final_models_frozen.json').read_text())
    selection = json.loads((EXP / 'selection_frozen_before_test.json').read_text())
    finals = json.loads((EXP / 'final_fit_records.json').read_text())
    assert R.common.sha(EXP / 'selection_frozen_before_test.json') == frozen['selection_sha256']
    for item in finals:
        assert R.common.sha(Path(item['out']) / 'checkpoints/last.pt') == frozen['final_checkpoints'][item['out']]
    rows = {r['athlete_id']: r for r in R.common.manifest()['sessions']}
    test = R.load_person(rows['甲'], 'eval')
    R.dump(EXP / 'outer_access.json', dict(accessed_at=R.now(), freeze_sha256=R.common.sha(EXP / 'all_final_models_frozen.json'),
           release_gate_sha256=R.common.sha(release_path), test_points=int((test['y'] >= 0).sum()), people=['甲']))
    results = []
    for item in finals:
        c = item['candidate']
        result = R.evaluate(Path(item['out']), c, item['seed'], item['refit'], source_record(c['name']), test, item['role'])
        results.append(result)
    historical = ROOT / 'runs' / P['historical_full_label_run']
    reproduction = next(r for r in results if r['candidate'] == 'original' and r['seed'] == 42)
    old = torch.load(historical / 'checkpoints/last.pt', map_location='cpu', weights_only=False)
    new = torch.load(reproduction['checkpoint'], map_location='cpu', weights_only=False)
    exact = all(torch.equal(v, new['model_state_dict']['base.' + k]) for k, v in old['model_state_dict'].items())
    with np.load(historical / 'predictions/test_predictions.npz') as a, np.load(ROOT / 'runs' / reproduction['run_id'] / 'predictions/test_predictions.npz') as b:
        probabilities_exact = np.array_equal(a['probabilities'], b['probabilities'])
    repro = dict(weights_exact=exact, probabilities_exact=probabilities_exact,
                 historical_macro_f1=json.loads((historical / 'metrics.json').read_text())['macro_f1'], current_macro_f1=reproduction['macro_f1'])
    table = [dict(run_id=r['run_id'], role=r['role'], candidate=r['candidate'], seed=r['seed'],
                  macro_f1=r['macro_f1'], balanced_accuracy=r['balanced_accuracy'], accuracy=r['accuracy'],
                  f1_at_25=r['temporal']['segmental']['f1_at_25']['f1'], epochs=r['refit']['epochs_ran'], updates=r['refit']['steps'],
                  trainable_parameters=r['trainable_parameters'], peak_allocated_mib=r['refit']['peak_allocated_mib'],
                  refit_seconds=r['refit']['elapsed_seconds'], checkpoint=r['checkpoint']) for r in results]
    R.H.write_csv(EXP / 'final_results.csv', table)
    R.dump(EXP / 'summary.json', dict(status='completed', completed_at=R.now(), protocol=P, selection=selection, results=table,
           historical_reproduction=repro, source_only_model_selection=True, all_final_models_frozen_before_test=True,
           combined_selection_sha256=P['combined_selection_sha256'], release_gate_sha256=R.common.sha(release_path)))
    R.log(None, dict(event='detail_final_confirmation_complete', results=table, historical_reproduction=repro))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--action', choices=['fit', 'evaluate', 'all'], default='fit')
    args = parser.parse_args()
    R, files, gpu = initialize()
    try:
        if args.action in ['fit', 'all']:
            fit(R, files, gpu)
        if args.action == 'all':
            while not Path(P['release_gate']).exists():
                time.sleep(2)
        if args.action in ['evaluate', 'all']:
            evaluate(R)
    except BaseException:
        if EXP.is_dir():
            fail = dict(status='failed', time=R.now(), traceback=traceback.format_exc())
            R.dump(EXP / 'failure.json', fail)
            for out in (ROOT / 'runs').glob(PREFIX + '_*seed*'):
                if out.name.startswith(PREFIX + '_source_'):
                    continue
                metrics = json.loads((out / 'metrics.json').read_text()) if (out / 'metrics.json').exists() else {}
                if metrics.get('status') != 'completed':
                    R.dump(out / 'failure.json', fail)
                    (out / 'summary.md').write_text('# Failed final experiment\n\n' + fail['traceback'])
                    R.registry(out, 'failed', dict(candidate=metrics.get('candidate', ''), seed=metrics.get('seed', 42)))
        raise


if __name__ == '__main__':
    main()
