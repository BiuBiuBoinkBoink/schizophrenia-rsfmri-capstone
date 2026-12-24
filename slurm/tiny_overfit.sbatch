#!/bin/bash
#SBATCH --job-name=cp2-tiny-overfit
#SBATCH --partition=gpu-2c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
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

"${PYTHON_BIN}" scripts/run_tiny_overfit.py \
  --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
  --tuning-lock metadata/split_seed42_tuning.lock.json \
  --medicalnet-weights weights/resnet_18_23dataset.pth \
  --output artifacts/tiny_overfit/full_backbone_seed42.json \
  --device cuda \
  --seed 42 \
  --maximum-epochs 100 \
  --learning-rate 0.001
