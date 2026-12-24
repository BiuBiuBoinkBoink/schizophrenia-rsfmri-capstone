#!/bin/bash
#SBATCH --job-name=cp2-xai-checks
#SBATCH --partition=gpu-2c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# Sanity checks on the frozen V1 Grad-CAM maps. No training, no new test metric.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
ARGS=()
for SEED in 42 123 2026; do
  RUN="repair_full_backbone_lr1e-4_patience50_seed${SEED}"
  ARGS+=(--checkpoint "runs/tuning/${RUN}/fine_tune_best.pt" --config "configs/production/${RUN}.yaml")
done
"${HOME}/.conda/envs/capstone-cp2/bin/python" scripts/run_xai_checks.py \
  --freeze artifacts/final_freeze.json "${ARGS[@]}" \
  --test-release metadata/split_seed42_test_release.csv \
  --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
  --test-predictions runs/final_test/test_predictions.csv \
  --region-map metadata/aal_regions_3mm.npz \
  --output artifacts/ch4_xai_checks/xai_checks.json --device cuda
