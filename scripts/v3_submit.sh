#!/bin/bash
# Submit the v3 one-factor sweep, then one validation scoring job after all of them.
# Usage: bash scripts/v3_submit.sh            (all runs not yet started)
#        bash scripts/v3_submit.sh RUN_ID     (one run only, for a pilot)
set -euo pipefail
cd "$HOME/capstone-cp2"
ONLY="${1:-}"
IDS=()
for CONFIG in configs/production/v3/v3_*.yaml; do
  RUN="$(basename "${CONFIG}" .yaml)"
  if [[ -n "${ONLY}" && "${RUN}" != "${ONLY}" ]]; then continue; fi
  if [[ -e "runs/tuning/${RUN}" ]]; then echo "ALREADY_STARTED ${RUN}"; continue; fi
  SEED="${RUN##*_seed}"
  JOB="$(sbatch --parsable slurm/train.sbatch "${CONFIG}" "${RUN}" "${SEED}")"
  echo "SUBMITTED ${RUN} ${JOB}"
  IDS+=("${JOB}")
done
if [[ -z "${ONLY}" && ${#IDS[@]} -gt 0 ]]; then
  DEP="$(IFS=:; echo "${IDS[*]}")"
  DIAG="$(sbatch --parsable --dependency=afterany:${DEP} slurm/v3_sweep_diagnose.sbatch)"
  echo "DIAGNOSE_JOB ${DIAG} after ${#IDS[@]} training jobs"
fi
