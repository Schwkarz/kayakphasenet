#!/usr/bin/env bash
set -euo pipefail
export PATH="/mnt/kayak-lab/conda_envs/kayak/bin:$PATH"
export TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
batch=$1
test -f "$batch/preflight.json"
scan=$batch/scan_$(date +%H%M%S_%N)
mkdir "$scan"
echo "$scan"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.free --format=csv | tee "$scan/gpus.csv"
df -h . | tee "$scan/disk.txt"
python -u scripts/train/launch_slip_depth.py "$batch/preflight.json" S12 2>&1 | tee "$scan/S12.log"
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -u scripts/train/launch_slip_depth.py "$batch/preflight.json" S$i S$((i+4)) S$((i+8)) >"$scan/gpu$i.log" 2>&1 &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
cat "$scan"/gpu?.log
exit "$rc"
