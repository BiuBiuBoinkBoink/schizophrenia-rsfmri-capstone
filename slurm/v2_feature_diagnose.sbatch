#!/bin/bash
#SBATCH --job-name=cp2-v2-feature-diag
#SBATCH --partition=gpu-2c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON_BIN="${HOME}/.conda/envs/capstone-cp2/bin/python"
RUN_ID="v2_aug_none_seed42"
OUTPUT="artifacts/v2_feature_diagnostics/${RUN_ID}.json"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "CAPSTONE_PYTHON_MISSING path=${PYTHON_BIN}" >&2
  exit 1
fi
if [[ -e metadata/split_seed42.csv ]]; then
  echo "FULL_LABELLED_SPLIT_PRESENT" >&2
  exit 1
fi
if [[ -e "${OUTPUT}" ]]; then
  echo "FEATURE_DIAGNOSTIC_ALREADY_EXISTS path=${OUTPUT}" >&2
  exit 1
fi
for REQUIRED in \
  "configs/production/v2/${RUN_ID}.yaml" \
  "runs/tuning/${RUN_ID}/head_best.pt" \
  "runs/tuning/${RUN_ID}/fine_tune_best.pt" \
  "weights/resnet_18_23dataset.pth"; do
  if [[ ! -f "${REQUIRED}" ]]; then
    echo "REQUIRED_FILE_MISSING path=${REQUIRED}" >&2
    exit 1
  fi
done
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

"${PYTHON_BIN}" scripts/diagnose_v2_features.py \
  --config "configs/production/v2/${RUN_ID}.yaml" \
  --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
  --tuning-lock metadata/split_seed42_tuning.lock.json \
  --medicalnet-weights weights/resnet_18_23dataset.pth \
  --run-directory "runs/tuning/${RUN_ID}" \
  --output "${OUTPUT}" \
  --device cuda
