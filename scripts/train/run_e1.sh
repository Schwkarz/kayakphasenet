#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/mnt/kayak-lab/conda_envs/kayak/bin/python}"
RUN_ID="${1:?usage: run_e1.sh RUN_ID TEST_ATHLETE VAL_ATHLETE [SEED]}"
TEST_ATHLETE="${2:?missing test athlete}"
VAL_ATHLETE="${3:?missing validation athlete}"
SEED="${4:-42}"
OUTPUT_DIR="${PROJECT_ROOT}/runs/${RUN_ID}"

if [[ -d "${OUTPUT_DIR}" ]] && [[ -n "$(find "${OUTPUT_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty run directory: ${OUTPUT_DIR}" >&2
  exit 2
fi

exec "${PYTHON_BIN}" "${PROJECT_ROOT}/src/main/e1_frozen_slip_linear/train_e1.py" \
  --manifest "${PROJECT_ROOT}/data/manifests/kayak_phase_v1/frozen_manifest.json" \
  --test-athlete "${TEST_ATHLETE}" \
  --val-athlete "${VAL_ATHLETE}" \
  --slip-root /mnt/kayak-lab/SLIP/SLIP \
  --checkpoint /mnt/kayak-lab/SLIP/SLIP/ckpt/SLIP_gemma270.pth \
  --seed "${SEED}" \
  --output-dir "${OUTPUT_DIR}"
