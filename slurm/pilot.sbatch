#!/bin/bash
#SBATCH --job-name=cp2-pilot
#SBATCH --partition=gpu-2c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"

PYTHON_BIN="${HOME}/.conda/envs/capstone-cp2/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "CAPSTONE_PYTHON_MISSING path=${PYTHON_BIN}" >&2
  exit 1
fi
echo "PYTHON_PREFLIGHT path=${PYTHON_BIN}"
"${PYTHON_BIN}" --version

if [[ -e metadata/split_seed42.csv ]]; then
  echo "FULL_LABELLED_SPLIT_PRESENT" >&2
  exit 1
fi

PYTHONPATH=src "${PYTHON_BIN}" - <<'PY'
from collections import Counter
from pathlib import Path

from capstone.train import read_tuning_manifest, verify_tuning_manifest_lock

manifest = Path("metadata/split_seed42_tuning_hpc.csv")
lock = Path("metadata/split_seed42_tuning.lock.json")
verify_tuning_manifest_lock(manifest, lock)
rows = read_tuning_manifest(manifest)
if len(rows) != 83:
    raise SystemExit(f"TUNING_ROW_COUNT_MISMATCH expected=83 actual={len(rows)}")
counts = Counter(row.split for row in rows)
if counts != {"train": 68, "validation": 15}:
    raise SystemExit(f"TUNING_SPLIT_COUNT_MISMATCH actual={dict(counts)}")
if any(row.split == "test" for row in rows):
    raise SystemExit("TUNING_TEST_ROWS_PRESENT")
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
  --config configs/pilot.yaml \
  --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
  --tuning-lock metadata/split_seed42_tuning.lock.json \
  --medicalnet-weights weights/resnet_18_23dataset.pth \
  --output runs/pilot_seed42 \
  --seed 42 \
  --device cuda \
  --num-workers 0
