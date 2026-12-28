#!/usr/bin/env python3
"""Four-GPU launcher for the frozen four-person label-budget experiment."""
import argparse
import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
PYTHON = Path('/mnt/kayak-lab/conda_envs/kayak/bin/python')
TZ = timezone(timedelta(hours=8))
PEOPLE = [('甲', 'p01'), ('乙', 'p02'), ('丙', 'p03'), ('丁', 'p04')]
EXPERIMENTS = ['E0', 'E2', 'APRETRAIN']
FRACTIONS = [.25, .5, 1.]
SEEDS = [42, 43, 44]
FIELDS = ['run_id', 'date', 'experiment', 'dataset', 'model', 'seed', 'git_commit',
          'status', 'best_val_metric', 'test_metric', 'checkpoint', 'notes']


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def register(row):
    with (ROOT / 'experiments/experiment_registry.csv').open('a+', newline='') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        reader = csv.DictReader(handle)
        assert reader.fieldnames == FIELDS
        assert row['run_id'] not in {x['run_id'] for x in reader}
        handle.seek(0, 2)
        csv.DictWriter(handle, fieldnames=FIELDS).writerow(row)
        handle.flush()
        fcntl.flock(handle, fcntl.LOCK_UN)


def free_gpus(minimum_mib):
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
        text=True,
    ).splitlines()
    return [int(line.split(',')[0]) for line in output if int(line.split(',')[1]) >= minimum_mib]


def all_jobs():
    jobs = [dict(experiment=e, fraction=f, subject=p, slug=s, seed=seed)
            for seed in SEEDS for f in FRACTIONS for e in EXPERIMENTS for p, s in PEOPLE]
    primers = [
        dict(experiment='E0', fraction=.25, subject='甲', slug='p01', seed=42),
        dict(experiment='E2', fraction=.25, subject='甲', slug='p01', seed=42),
        dict(experiment='APRETRAIN', fraction=.25, subject='甲', slug='p01', seed=42),
        dict(experiment='E2', fraction=1., subject='甲', slug='p01', seed=42),
    ]
    primer_keys = {(x['experiment'], x['fraction'], x['subject'], x['seed']) for x in primers}
    return primers + [x for x in jobs if (x['experiment'], x['fraction'], x['subject'], x['seed']) not in primer_keys]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', type=Path, required=True)
    parser.add_argument('--max-workers', type=int, default=4)
    parser.add_argument('--minimum-free-mib', type=int, default=3000)
    args = parser.parse_args()
    preflight = json.loads(args.preflight.read_text())
    assert preflight['status'] == 'passed' and preflight['gpu_available'] is True
    assert args.max_workers <= 4

    stamp = datetime.now(TZ).strftime('%Y%m%d_%H%M%S_%f')
    schedule = ROOT / 'experiments' / f'{stamp}_four_label_budget_gpu_schedule.json'
    planned = all_jobs()
    assert len(planned) == 108
    assert len({(x['experiment'], x['fraction'], x['subject'], x['seed']) for x in planned}) == 108
    pending = deque(planned)
    active = {}
    completed = []
    stop_after_active = False
    state = dict(
        status='running', stamp=stamp, created_at=datetime.now(TZ).isoformat(),
        preflight=str(args.preflight), protocol_sha256=preflight['protocol_sha256'],
        device='cuda', precision='float32', tf32=False, max_workers=args.max_workers,
        planned=planned, completed=completed, active=[], not_started=list(pending),
    )
    dump(schedule, state)
    print('SCHEDULE ' + str(schedule), flush=True)
    (ROOT / 'experiments/logs').mkdir(exist_ok=True)

    while pending or active:
        resources = [] if stop_after_active else free_gpus(args.minimum_free_mib)[:args.max_workers]
        for gpu in resources:
            if not pending or gpu in active:
                continue
            job = pending.popleft()
            fslug = {0.25: '025', 0.5: '050', 1.0: '100'}[job['fraction']]
            run_id = (f"{stamp}_labelbudget_{job['experiment'].lower()}_f{fslug}_"
                      f"test{job['slug']}_seed{job['seed']}")
            output = ROOT / 'runs' / run_id
            assert not output.exists()
            log = ROOT / 'experiments/logs' / f'{run_id}.log'
            handle = log.open('x')
            command = [
                str(PYTHON), str(ROOT / 'src/main/label_budget_20260914/run_label_budget.py'),
                '--experiment', job['experiment'], '--fraction', str(job['fraction']),
                '--test', job['subject'], '--seed', str(job['seed']), '--device', 'cuda',
                '--output', str(output),
            ]
            environment = os.environ.copy()
            environment.update(
                CUDA_VISIBLE_DEVICES=str(gpu), KAYAK_EXEC_DEVICE='cuda',
                KAYAK_RANDOM_ENCODER_SEED=str(job['seed']), OMP_NUM_THREADS='1',
                MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONUNBUFFERED='1',
                NVIDIA_TF32_OVERRIDE='0',
            )
            process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                       stdout=handle, stderr=subprocess.STDOUT)
            active[gpu] = dict(job=job, run_id=run_id, output=output, log=log,
                               handle=handle, process=process, command=command)
            print(json.dumps(dict(started=run_id, gpu=gpu, pid=process.pid), ensure_ascii=False), flush=True)

        state['active'] = [dict(**x['job'], run_id=x['run_id'], gpu=gpu,
                                pid=x['process'].pid) for gpu, x in active.items()]
        state['not_started'] = list(pending)
        dump(schedule, state)

        for gpu, running in list(active.items()):
            exit_code = running['process'].poll()
            if exit_code is None:
                continue
            running['handle'].close()
            running['output'].mkdir(exist_ok=True)
            shutil.copy2(running['log'], running['output'] / 'train.log')
            metrics = {}
            if (running['output'] / 'metrics.json').exists():
                metrics = json.loads((running['output'] / 'metrics.json').read_text())
            audit_code = None
            success = exit_code == 0 and metrics.get('status') == 'completed'
            if success:
                with (running['output'] / 'artifacts/audit.log').open('x') as handle:
                    audit_code = subprocess.run(
                        [str(PYTHON), str(ROOT / 'scripts/eval/audit_label_budget_20260914.py'),
                         '--run', str(running['output'])],
                        cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                    ).returncode
                success = audit_code == 0
            status = 'completed' if success else 'failed'
            if not (running['output'] / 'metrics.json').exists():
                dump(running['output'] / 'metrics.json',
                     dict(status='failed', run_id=running['run_id'], exit_code=exit_code))
            if not (running['output'] / 'summary.md').exists():
                (running['output'] / 'summary.md').write_text(
                    f"# Failed\n\nExit {exit_code}; audit {audit_code}; see train.log.\n")
            model_name = {
                'E0': 'RawIMU-TCN', 'E2': 'FrozenPretrainedSLIP-TCN',
                'APRETRAIN': 'FrozenRandomSLIP-TCN',
            }[running['job']['experiment']]
            register(dict(
                run_id=running['run_id'], date=datetime.now(TZ).isoformat(),
                experiment=f"{running['job']['experiment']}_label_budget",
                dataset='kayak_phase_v2_four_label_budget_20260914', model=model_name,
                seed=running['job']['seed'], git_commit='NO_COMMIT', status=status,
                best_val_metric=metrics.get('best_val_macro_f1', ''),
                test_metric=metrics.get('macro_f1', ''), checkpoint=metrics.get('checkpoint', ''),
                notes=(f"fraction={running['job']['fraction']}; four-person gold cohort; GPU FP32; "
                       f"July excluded; outer test full; audit={audit_code}; schedule={schedule.name}"),
            ))
            entry = dict(
                **running['job'], run_id=running['run_id'], status=status,
                exit_code=exit_code, audit_exit_code=audit_code,
                macro_f1=metrics.get('macro_f1'), micro_f1=metrics.get('micro_f1'),
                elapsed_seconds=metrics.get('elapsed_seconds'),
                peak_gpu_memory_mb=metrics.get('peak_gpu_memory_mb'),
            )
            completed.append(entry)
            del active[gpu]
            print(json.dumps(dict(completed=entry, progress=f'{len(completed)}/{len(planned)}'),
                             ensure_ascii=False), flush=True)
            if not success:
                stop_after_active = True
                state['status'] = 'needs_attention'

        state['completed'] = completed
        state['active'] = [dict(**x['job'], run_id=x['run_id'], gpu=gpu,
                                pid=x['process'].pid) for gpu, x in active.items()]
        state['not_started'] = list(pending)
        dump(schedule, state)
        if stop_after_active and not active:
            return 1
        if not active and pending:
            print(json.dumps(dict(waiting_for_gpu=True, remaining=len(pending),
                                  minimum_free_mib=args.minimum_free_mib)), flush=True)
        time.sleep(5)

    state.update(status='completed', finished_at=datetime.now(TZ).isoformat(),
                 completed=completed, active=[], not_started=[])
    dump(schedule, state)
    print('ALL_DONE ' + str(schedule), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
