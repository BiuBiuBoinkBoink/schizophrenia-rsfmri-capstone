#!/bin/bash
#SBATCH --job-name=cp2-v2-fit-diag
#SBATCH --partition=gpu-2c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
MODE="${1:?MODE is required}"
SEED="${2:?SEED is required}"
case "${MODE}" in
  none|fixed|epoch) ;;
  *) echo "INVALID_AUGMENTATION_MODE mode=${MODE}" >&2; exit 1 ;;
esac
case "${SEED}" in
  42|123|2026) ;;
  *) echo "INVALID_SEED seed=${SEED}" >&2; exit 1 ;;
esac

RUN_ID="v2_aug_${MODE}_seed${SEED}"
PYTHON_BIN="${HOME}/.conda/envs/capstone-cp2/bin/python"
OUTPUT="artifacts/v2_training_fit_diagnostics/${RUN_ID}.json"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "CAPSTONE_PYTHON_MISSING path=${PYTHON_BIN}" >&2
  exit 1
fi
if [[ -e metadata/split_seed42.csv ]]; then
  echo "FULL_LABELLED_SPLIT_PRESENT" >&2
  exit 1
fi
if [[ -e "${OUTPUT}" ]]; then
  echo "DIAGNOSTIC_ALREADY_EXISTS path=${OUTPUT}" >&2
  exit 1
fi
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

"${PYTHON_BIN}" scripts/diagnose_validation_predictions.py \
  --config "configs/production/v2/${RUN_ID}.yaml" \
  --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
  --tuning-lock metadata/split_seed42_tuning.lock.json \
  --checkpoint "runs/tuning/${RUN_ID}/fine_tune_best.pt" \
  --output "${OUTPUT}" \
  --device cuda \
  --split train \
  --threshold 0.5
