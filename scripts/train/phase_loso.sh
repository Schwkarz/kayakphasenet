#!/usr/bin/env bash
set -euo pipefail
export PATH="/mnt/kayak-lab/conda_envs/kayak/bin:$PATH"
export TZ=Asia/Shanghai CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
folder=$1
test -f "$folder/features.json"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.free --format=csv | tee "$folder/before_training.csv"
df -h . > "$folder/disk.txt"
python - "$folder" <<'PY'
import sys,hashlib,json
from pathlib import Path
p=Path(sys.argv[1])
sources=json.loads((p/'features.json').read_text())['sources']
for f in ['src/main/phase_loso/nested.py','scripts/train/phase_loso.sh','scripts/plot/plot_phase_loso.py','scripts/train/launch_phase_loso.py','scripts/aggregate/report_phase_comparison.py']:
    sources[f]=hashlib.sha256(Path(f).read_bytes()).hexdigest()
with (p/'locked_sources.json').open('x') as f:json.dump(sources,f,indent=2)
PY
branches=(S4 S8 S12 L3)
pids=()
for s in 42 43 44; do
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i PYTHONHASHSEED=$s python -u scripts/train/launch_phase_loso.py "$folder" "${branches[i]}" "$s" > "$folder/job_${i}_$s.log" 2>&1 &
    pids+=($!)
  done
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
cat "$folder"/job_*.log
exit "$rc"
