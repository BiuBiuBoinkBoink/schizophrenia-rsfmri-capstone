#!/bin/bash
#SBATCH --job-name=cp2-transfer-cv
#SBATCH --partition=gpu-2c-l4-1g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

# One arm of the pretrained versus random weights comparison (68 training participants only).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
ARM="${1:?ARM is required}"
if [[ -e metadata/split_seed42.csv ]]; then echo "FULL_LABELLED_SPLIT_PRESENT" >&2; exit 1; fi
PYTHON_BIN="${HOME}/.conda/envs/capstone-cp2/bin/python"
"${PYTHON_BIN}" scripts/verify_medicalnet_weight.py \
  --weight weights/resnet_18_23dataset.pth --metadata metadata/medicalnet_dependency.json
"${PYTHON_BIN}" scripts/run_transfer_cv.py --arm "${ARM}" \
  --config configs/production/repair_full_backbone_lr1e-4_patience50_seed42.yaml \
  --tuning-manifest metadata/split_seed42_tuning_hpc.csv \
  --tuning-lock metadata/split_seed42_tuning.lock.json \
  --folds metadata/transfer_cv_folds.json \
  --medicalnet-weights weights/resnet_18_23dataset.pth \
  --output runs/ch4_transfer_cv --device cuda
