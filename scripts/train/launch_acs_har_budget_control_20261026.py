"""Launch only the frozen supplemental supervised control on an available GPU."""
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
ap.add_argument('--output', required=True, type=Path)
ap.add_argument('--control', required=True, type=Path)
args = ap.parse_args()
query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,memory.used,utilization.gpu',
                                 '--format=csv,noheader,nounits'], text=True)
gpus = [list(map(int, r)) for r in csv.reader(io.StringIO(query))]
gpu = max(gpus, key=lambda r: r[1])
if gpu[1] < 1600:
    print(json.dumps(dict(status='waiting_for_gpu_memory', snapshot=gpus)))
    raise SystemExit(3)
args.control.mkdir(parents=True, exist_ok=False)
env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu[0]), CUBLAS_WORKSPACE_CONFIG=':4096:8',
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
           PYTHONHASHSEED='42', PYTHONUNBUFFERED='1')
command = [PYTHON, '-u', str(ROOT / 'src/main/acs_har_pilot_20261026/run_budget_control.py'),
           '--output', str(args.output)]
with (args.control / 'process.log').open('w') as log:
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
record = dict(pid=process.pid, gpu=gpu[0], gpu_snapshot=gpus, command=command, started=time.time())
(args.control / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
