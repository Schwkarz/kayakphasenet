#!/usr/bin/env bash
set -euo pipefail
export PATH="/mnt/kayak-lab/conda_envs/kayak/bin:$PATH"
export TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=42 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=experiments/limu_shallow/20261218; mkdir -p $D
batch=$D/$(date +%H%M%S_%N)
mkdir "$batch"
echo "$batch"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.free --format=csv | tee "$batch/gpus.csv"
df -h . | tee "$batch/disk.txt"
python -u scripts/eval/preflight_limu_shallow.py "$batch/preflight.json" 2>&1 | tee "$batch/preflight.log"
pids=()
for i in 0 1 2 3; do
    b=L$((i+3))
    CUDA_VISIBLE_DEVICES=$i python -u scripts/train/launch_limu_shallow.py "$batch/preflight.json" "$b" >"$batch/$b.log" 2>&1 &
    pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
cat "$batch"/L?.log
exit "$rc"
