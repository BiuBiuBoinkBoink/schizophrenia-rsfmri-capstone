#!/bin/bash
#SBATCH --job-name=cp2-v3-winner-test
#SBATCH --partition=gpu-2c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# One-time locked-test follow-up for the v3 search winner
# (fine-tune lr 1e-5, batch 4, dropout 0.3). Same pipeline as V1 job 8605:
# validation-only threshold, freeze, then a single locked-test evaluation.
# V1 artifacts (artifacts/final_freeze.json, runs/final_test) are not touched.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON_BIN="${HOME}/.conda/envs/capstone-cp2/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "CAPSTONE_PYTHON_MISSING path=${PYTHON_BIN}" >&2
  exit 1
fi
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

TAG="v3_lr1e-05_do0.3"
ENSEMBLE="artifacts/validation_ensemble/${TAG}_three_seed.json"
FREEZE="artifacts/final_freeze_${TAG}.json"
OUT_DIR="runs/final_test_${TAG}"
for path in "${ENSEMBLE}" "${FREEZE}" "${OUT_DIR}"; do
  if [[ -e "${path}" ]]; then
    echo "ALREADY_EXISTS ${path}" >&2
    exit 1
  fi
done

CHECKPOINT_ARGS=()
CONFIG_ARGS=()
DIAG_ARGS=()
for SEED in 42 123 2026; do
  RUN="${TAG}_seed${SEED}"
  CHECKPOINT_ARGS+=(--checkpoint "runs/tuning/${RUN}/fine_tune_best.pt")
  CONFIG_ARGS+=(--config "configs/production/v3/${RUN}.yaml")
  DIAG_ARGS+=(--input "artifacts/v3_sweep_diagnostics/${RUN}.json")
done

"${PYTHON_BIN}" scripts/calibrate_validation_ensemble.py \
  "${DIAG_ARGS[@]}" \
  --output "${ENSEMBLE}" > /dev/null
echo "CALIBRATED ${ENSEMBLE}"

"${PYTHON_BIN}" scripts/freeze_final_model.py \
  --ensemble "${ENSEMBLE}" \
  "${CHECKPOINT_ARGS[@]}" \
  "${CONFIG_ARGS[@]}" \
  --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
  --tuning-lock metadata/split_seed42_tuning.lock.json \
  --evaluation-code scripts/evaluate_locked_test.py \
  --output "${FREEZE}"
echo "FROZEN ${FREEZE}"

"${PYTHON_BIN}" scripts/evaluate_locked_test.py \
  --freeze "${FREEZE}" \
  "${CHECKPOINT_ARGS[@]}" \
  "${CONFIG_ARGS[@]}" \
  --test-release metadata/split_seed42_test_release.csv \
  --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
  --output-directory "${OUT_DIR}" \
  --device cuda
echo "TESTED ${OUT_DIR}"
echo "V3_WINNER_TEST_DONE"
