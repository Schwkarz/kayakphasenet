#!/usr/bin/env bash
set -euo pipefail
export PATH="/mnt/kayak-lab/conda_envs/kayak/bin:$PATH"
export TZ=Asia/Shanghai CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
folder=$1
mkdir -p "$(dirname "$folder")"
mkdir "$folder"
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.free --format=csv | tee "$folder/gpus.csv"
df -h . > "$folder/disk.txt"
pids=()
branches=(S4 S8 S12 L3)
for i in 0 1 2 3; do
  ( export CUDA_VISIBLE_DEVICES=$i
    for s in 43 44; do
      PYTHONHASHSEED=$s python -u scripts/train/launch_phase_seeds.py "$folder" "${branches[i]}" "$s" || exit 1
      sleep 2
    done
  ) >"$folder/gpu$i.log" 2>&1 &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
cat "$folder"/gpu*.log
exit "$rc"
