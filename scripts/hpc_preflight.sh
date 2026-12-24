#!/usr/bin/env bash

set -euo pipefail

output_path="${1:-artifacts/hpc_preflight/preflight.txt}"
output_directory="$(dirname "${output_path}")"
mkdir -p "${output_directory}"

{
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "user=${USER:-unknown}"
  echo "host=$(hostname)"
  echo

  echo "[working_directory]"
  pwd
  echo

  echo "[storage]"
  df -h .
  echo

  echo "[modules]"
  module --default avail
  echo

  echo "[slurm_commands]"
  command -v sbatch
  command -v srun
  command -v squeue
  command -v sacct
  echo

  echo "[partition]"
  sinfo -p gpu-2c-l4-1g
  echo

  echo "[queue]"
  squeue -u "${USER}"
  echo

  echo "[accounting_today]"
  sacct -u "${USER}" --starttime today
  echo

  echo "[conda_environment]"
  module load miniconda3/25.7.0
  source /application/miniconda3/25.7.0/etc/profile.d/conda.sh
  conda activate capstone-cp2
  conda --version
  python --version
  command -v python
  python -m pip --version
  python -c "import torch; print('torch', torch.__version__); print('cuda_build', torch.version.cuda)"
} 2>&1 | tee "${output_path}"
