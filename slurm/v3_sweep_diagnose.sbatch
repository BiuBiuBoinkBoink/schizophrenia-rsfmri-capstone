#!/bin/bash
#SBATCH --job-name=cp2-v3-diag
#SBATCH --partition=gpu-2c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# Score every v3 sweep run, and the three repaired centre-point runs, on validation only.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON_BIN="${HOME}/.conda/envs/capstone-cp2/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "CAPSTONE_PYTHON_MISSING path=${PYTHON_BIN}" >&2
  exit 1
fi
if [[ -e metadata/split_seed42.csv ]]; then
  echo "FULL_LABELLED_SPLIT_PRESENT" >&2
  exit 1
fi
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
OUT_DIR="artifacts/v3_sweep_diagnostics"
mkdir -p "${OUT_DIR}"

score() {
  local run_id="$1" config="$2"
  local checkpoint="runs/tuning/${run_id}/fine_tune_best.pt"
  local output="${OUT_DIR}/${run_id}.json"
  if [[ -e "${output}" ]]; then echo "SKIP_EXISTS ${run_id}"; return; fi
  if [[ ! -f "${checkpoint}" ]]; then echo "SKIP_NO_CHECKPOINT ${run_id}"; return; fi
  "${PYTHON_BIN}" scripts/diagnose_validation_predictions.py \
    --config "${config}" \
    --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
    --tuning-lock metadata/split_seed42_tuning.lock.json \
    --checkpoint "${checkpoint}" \
    --output "${output}" \
    --device cuda \
    --split validation \
    --threshold 0.5 > /dev/null
  echo "SCORED ${run_id}"
}

for SEED in 42 123 2026; do
  RUN="repair_full_backbone_lr1e-4_patience50_seed${SEED}"
  score "${RUN}" "configs/production/${RUN}.yaml"
done
for CONFIG in configs/production/v3/v3_*.yaml; do
  RUN="$(basename "${CONFIG}" .yaml)"
  score "${RUN}" "${CONFIG}"
done
echo "V3_DIAGNOSE_DONE"
