#!/bin/bash
#SBATCH --job-name=cp2-val-diag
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

"${PYTHON_BIN}" scripts/diagnose_validation_predictions.py \
  --config configs/production/generated/reduced_learning_rate_fine_tune_learning_rate_1e-05_seed42.yaml \
  --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
  --tuning-lock metadata/split_seed42_tuning.lock.json \
  --checkpoint runs/tuning/reduced_learning_rate_fine_tune_learning_rate_1e-05_seed42/fine_tune_best.pt \
  --checkpoint runs/tuning/reduced_confirmation_fine_tune_learning_rate_1e-05_seed123/fine_tune_best.pt \
  --checkpoint runs/tuning/reduced_confirmation_fine_tune_learning_rate_1e-05_seed2026/fine_tune_best.pt \
  --output artifacts/validation_diagnostics/confirmed_learning_rate_1e-05.json \
  --device cuda \
  --threshold 0.5
