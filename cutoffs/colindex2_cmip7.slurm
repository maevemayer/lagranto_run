#!/bin/bash
#SBATCH --job-name=colindex2
#SBATCH --partition=zen4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/homedata/%u/lagranto_run/slurm_logs/%x-%j.out
# Cut-off lows and troughs with tracks for the event summers of the all-TXx runs (colindex2_cmip7.py), from this folder:
#   sbatch colindex2_cmip7.slurm prepare --member r6i1p1f1        once, first
#   sbatch colindex2_cmip7.slurm run --member r6i1p1f1            finished summers are kept: resubmitting continues
set -euo pipefail
PY="${PY:-/homedata/${USER}/conda/thesis/bin/python}"
if [[ "${1:-}" == prepare ]]; then T=${SLURM_CPUS_PER_TASK:-12}; else T=1; fi
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"${PY}" colindex2_cmip7.py "$@"
