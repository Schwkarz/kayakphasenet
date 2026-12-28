"""CPU audit of conditional detail confirmation and the shared test barrier."""
from pathlib import Path
import csv
import datetime as dt
import importlib.util
import json
import sys

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
EXP = ROOT / 'experiments/kayakphase_full_detail/20261030_final'
SPEC = importlib.util.spec_from_file_location('full_detail_final_shared_audit', ROOT / 'scripts/eval/audit_kayakphase_full_improve_20261030.py')
A = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = A
SPEC.loader.exec_module(A)


def main():
    audit = A.Audit(ROOT, EXP)
    audit.protocol_file = ROOT / 'configs/kayakphase_full_detail_20261030/final_protocol.yaml'
    audit.p = A.read(audit.protocol_file)
    p = audit.p
    audit.prefix = p['run_prefix']
    audit.summary = A.read(EXP / 'summary.json')
    audit.selection = A.read(EXP / 'selection_frozen_before_test.json')
    audit.frozen = A.read(EXP / 'all_final_models_frozen.json')
    audit.access = A.read(EXP / 'outer_access.json')
    A.check(audit.summary['status'] == 'completed', 'final experiment complete')
    A.close(audit.summary['protocol'], p, 'final protocol')
    A.check(p['label_fraction'] == 1. and p['confirmation_seeds'] == [42, 43, 44]
            and p['refit_epochs'] == 4 and p['unlabeled_people'] == [] and not p['july_used'], 'final fixed protocol')
    A.check(A.sha(p['combined_selection_path']) == p['combined_selection_sha256']
            == audit.selection['combined_selection_sha256'] == audit.summary['combined_selection_sha256'], 'combined source freeze hash')
    combined = A.read(p['combined_selection_path'])
    primary = combined.get('global_primary', combined.get('winner', combined.get('primary')))
    if isinstance(primary, dict):
        primary = primary.get('candidate', primary.get('name'))
    main_exp = ROOT / 'experiments/kayakphase_full_improve/20261030_full_label'
    old_source = A.read(main_exp / 'source_candidates.json')
    extra_source = A.read(p['source_extension_summary'])
    candidates = old_source[1:] + [extra_source['result']]
    winner = max(candidates, key=lambda r: r['score'])
    A.check(primary == winner['candidate'] == 'detail_plain', 'recomputed combined source ranking')
    A.check(A.read(p['source_extension_audit'])['status'] == 'passed', 'independent source extension audit')
    implementation = A.read(EXP / 'implementation_frozen.json')
    for path, digest in implementation['files'].items():
        A.check(A.sha(path) == digest, 'final frozen implementation/source: ' + path)
    A.check(implementation['source_extension_audit_sha256'] == A.sha(p['source_extension_audit']), 'source audit hash')
    A.check(A.sha(audit.protocol_file) == audit.selection['protocol_sha256'], 'protocol frozen before fit')
    A.check(A.sha(EXP / 'selection_frozen_before_test.json') == audit.frozen['selection_sha256'], 'selection hash')
    A.check(A.sha(EXP / 'all_final_models_frozen.json') == audit.access['freeze_sha256'], 'final freeze/access hash')
    release = A.read(p['release_gate'])
    A.check(release['combined_selection_sha256'] == p['combined_selection_sha256']
            and release['extra_final_freeze_sha256'] == A.sha(EXP / 'all_final_models_frozen.json')
            and release['all_planned_models_frozen_before_current_test'], 'release gate values')
    A.check(A.sha(p['release_gate']) == audit.access['release_gate_sha256'] == audit.summary['release_gate_sha256'], 'release gate hash')
    main_freeze = A.read(main_exp / 'all_final_models_frozen.json')
    main_access = A.read(main_exp / 'outer_access.json')
    parse = dt.datetime.fromisoformat
    A.check(parse(audit.selection['frozen_at']) <= parse(audit.frozen['frozen_at']), 'extra source selection before refit freeze')
    A.check(max(parse(audit.frozen['frozen_at']), parse(main_freeze['frozen_at']))
            <= min(parse(audit.access['accessed_at']), parse(main_access['accessed_at'])), 'all main and extra weights before first current test access')
    A.check(A.sha(audit.common.MANIFEST) == p['manifest_sha256'], 'full-label manifest')
    rows = {r['athlete_id']: r for r in audit.common.manifest()['sessions']}
    audit.data = {role: {person: audit.common.data_for(rows[person], role, False)
                         for person in p['source_people'] + ['甲']} for role in ['train', 'eval']}
    A.check(A.sha(p['encoder_checkpoint']) == p['encoder_checkpoint_sha256'], 'encoder hash')
    # Source reference is intentionally in the original experiment, not rerun.
    audit.run_dir = lambda run_id: ROOT / 'runs' / (
        p['source_run_map']['original'] if run_id == p['run_prefix'] + '_source_original_seed42' else run_id)
    audit.final_checks()
    reproduction = audit.historical_check()
    with (ROOT / 'experiments/experiment_registry.csv').open(encoding='utf-8-sig') as f:
        registry = list(csv.DictReader(f))
    for run_id in audit.run_results:
        entries = [r for r in registry if r['run_id'] == run_id]
        A.check(entries and entries[-1]['status'] == 'completed', 'registry complete: ' + run_id)
    output = dict(status='passed', audited_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                  combined_source_ranking_recomputed=True, global_primary='detail_plain',
                  all_main_and_extra_models_frozen_before_first_current_outer_access=True,
                  explicit_release_gate_hash_verified=True, six_final_runs_verified=True,
                  three_seed_full_label_budget_initialization_order_exact=True,
                  all_point_and_temporal_metrics_recomputed=True, source_test_isolation_verified=True,
                  source_protocol_and_histories_unchanged=True, source_files_verified=audit.sources_verified,
                  final_best_val_role='seed42_source_inner_checkpoint_from_each_candidate_reference',
                  historical_reproduction=reproduction, runs=audit.run_results, july_used=False)
    (EXP / 'audit.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status='passed', runs=len(audit.run_results), historical_reproduction=reproduction)), flush=True)


if __name__ == '__main__':
    main()
