"""Launch one resource-bounded GPU job and retain the exact invocation."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/mnt/kayak-lab/SLIP/kayak')
PYTHON = '/mnt/kayak-lab/conda_envs/kayak/bin/python'

ap = argparse.ArgumentParser()
ap.add_argument('--action', choices=['preflight', 'pilot'], required=True)
ap.add_argument('--output', required=True, type=Path)
ap.add_argument('--control', required=True, type=Path)
ap.add_argument('--minimum-free-mb', type=int, default=1600)
args = ap.parse_args()
query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,memory.used,utilization.gpu',
                                 '--format=csv,noheader,nounits'], text=True)
gpus = [list(map(int, row)) for row in csv.reader(io.StringIO(query))]
chosen = max(gpus, key=lambda row: row[1])
if chosen[1] < args.minimum_free_mb:
    print(json.dumps(dict(status='waiting_for_gpu_memory', minimum_free_mb=args.minimum_free_mb,
                          available_gpus=gpus)))
    raise SystemExit(3)
args.control.mkdir(parents=True, exist_ok=False)
env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(chosen[0]), CUBLAS_WORKSPACE_CONFIG=':4096:8',
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
           PYTHONHASHSEED='42', PYTHONUNBUFFERED='1')
command = [PYTHON, '-u', str(ROOT / 'src/main/acs_har_july_20261027/run_experiment.py'),
           '--action', args.action, '--output', str(args.output)]
with (args.control / 'process.log').open('w') as log:
    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
record = dict(status='launched', action=args.action, pid=child.pid, gpu=chosen[0],
              gpu_snapshot=gpus, command=command, output=str(args.output), launched_at=time.time(),
              log=str(args.control / 'process.log'), control=str(args.control))
(args.control / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
