#!/bin/bash
#SBATCH --job-name=tclimens
#SBATCH --partition=zen4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=/homedata/%u/lagranto_run/slurm_logs/%x-%A_%a.out
# ---------------------------------------------------------------------------
# Pass 1 of the ensemble-mean TCLIM (ensmean_tclim.py), one array task per year:
#   sbatch --array=0-70%10 --export=ALL,TCLIM_Y0=1951,CMIP_ERA=7,CMIP6_MODEL=...,CMIP6_EXP=...,\
#          TCLIM_MEMBERS=...,TCLIM_DIR=... ensmean_tclim.slurm
# year = TCLIM_Y0 + SLURM_ARRAY_TASK_ID (array indices must stay small). Existing years are skipped.
# ---------------------------------------------------------------------------
set -euo pipefail
HERE="${PIPELINE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"
source "${HERE}/config.sh"          # activates the conda env, sets PYTHON
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

"${PYTHON}" "${HERE}/ensmean_tclim.py" --first-year "${TCLIM_Y0}"
