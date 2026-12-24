#!/bin/bash
#SBATCH --job-name=cp2-train
#SBATCH --partition=gpu-2c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

CONFIG_PATH="${1:?CONFIG_PATH is required}"
RUN_ID="${2:?RUN_ID is required}"
SEED="${3:?SEED is required}"
case "${SEED}" in
  42|123|2026) ;;
  *) echo "INVALID_TRAINING_SEED seed=${SEED}" >&2; exit 1 ;;
esac

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "RUN_CONFIG_MISSING path=${CONFIG_PATH}" >&2
  exit 1
fi

OUTPUT_DIRECTORY="runs/tuning/${RUN_ID}"
if [[ -e "${OUTPUT_DIRECTORY}/run_metadata.json" ]]; then
  echo "COMPLETED_RUN_DIRECTORY_EXISTS path=${OUTPUT_DIRECTORY}" >&2
  exit 1
fi
if [[ -e "${OUTPUT_DIRECTORY}" ]]; then
  echo "RUN_DIRECTORY_EXISTS path=${OUTPUT_DIRECTORY}" >&2
  exit 1
fi

if [[ -e metadata/split_seed42.csv ]]; then
  echo "FULL_LABELLED_SPLIT_PRESENT" >&2
  exit 1
fi

PYTHON_BIN="${HOME}/.conda/envs/capstone-cp2/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "CAPSTONE_PYTHON_MISSING path=${PYTHON_BIN}" >&2
  exit 1
fi
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
echo "TRAIN_PREFLIGHT run_id=${RUN_ID} seed=${SEED} python=${PYTHON_BIN}"

PYTHONPATH=src "${PYTHON_BIN}" - <<'PY'
from collections import Counter
from pathlib import Path

from capstone.train import read_tuning_manifest, verify_tuning_manifest_lock

manifest = Path("metadata/split_seed42_tuning_hpc.csv")
lock = Path("metadata/split_seed42_tuning.lock.json")
verify_tuning_manifest_lock(manifest, lock)
rows = read_tuning_manifest(manifest)
counts = Counter(row.split for row in rows)
if len(rows) != 83 or counts != {"train": 68, "validation": 15}:
    raise SystemExit(f"TUNING_MANIFEST_INVALID rows={len(rows)} counts={dict(counts)}")
print("TUNING_PREFLIGHT_OK rows=83 train=68 validation=15 test=0")
PY

"${PYTHON_BIN}" scripts/verify_medicalnet_weight.py \
  --weight weights/resnet_18_23dataset.pth \
  --metadata metadata/medicalnet_dependency.json

"${PYTHON_BIN}" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA_UNAVAILABLE")
print(f"CUDA_PREFLIGHT_OK device={torch.cuda.get_device_name(0)}")
PY

"${PYTHON_BIN}" scripts/train.py run \
  --config "${CONFIG_PATH}" \
  --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
  --tuning-lock metadata/split_seed42_tuning.lock.json \
  --medicalnet-weights weights/resnet_18_23dataset.pth \
  --output "${OUTPUT_DIRECTORY}" \
  --seed "${SEED}" \
  --device cuda \
  --num-workers 0
