#!/usr/bin/env python3
"""Compute locked temporal metrics for every completed label-budget run."""
import argparse
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
PYTHON = Path('/mnt/kayak-lab/conda_envs/kayak/bin/python')
TZ = timezone(timedelta(hours=8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--schedule', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    state = json.loads(args.schedule.read_text())
    assert state['status'] == 'completed' and len(state['completed']) == 108
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for index, entry in enumerate(state['completed'], 1):
        assert entry['status'] == 'completed' and entry['audit_exit_code'] == 0
        run = ROOT / 'runs' / entry['run_id']
        log = run / 'artifacts/temporal_metrics.log'
        with log.open('x') as handle:
            code = subprocess.run(
                [str(PYTHON), str(ROOT / 'scripts/eval/temporal_segmentation_metrics_20260913.py'),
                 '--run', str(run)], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
            ).returncode
        assert code == 0, (run, code)
        temporal = json.loads((run / 'artifacts/temporal_metrics.json').read_text())
        records.append(dict(run_id=run.name, status='passed',
                            f1_at_25=temporal['segmental']['f1_at_25']['f1'],
                            edit_score=temporal['edit_score']))
        if index % 12 == 0:
            print(json.dumps(dict(progress=f'{index}/108')), flush=True)
    payload = dict(status='passed', created_at=datetime.now(TZ).isoformat(),
                   schedule=str(args.schedule), runs=len(records), records=records)
    (args.output / 'finalization.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status='passed', runs=len(records), output=str(args.output)), ensure_ascii=False))


if __name__ == '__main__':
    main()
