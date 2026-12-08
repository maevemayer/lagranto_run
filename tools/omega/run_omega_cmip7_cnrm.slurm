#!/bin/bash
#SBATCH --job-name=omega_c7
#SBATCH --partition=zen4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/homedata/%u/omega_check/logs/%x_%j.log
# ---------------------------------------------------------------------------
# omega check of CMIP7 CNRM-ESM2-1e (esm-hist r6i1p1f1, g105) on /bdd/CMIP7, JJA 2000.
# CMIP7 has no instantaneous wap for this model, only daily means on 19 pressure levels
# (day/wap/tavg-p19-hxy-u): the check is --daily (6-hourly computed omega averaged to days).
#   1. regrid check: which latitude rows of g105 were interpolated from ARPEGE's reduced grid
#      -> results/CNRM-ESM2-1e/regrid/regrid_CNRM-ESM2-1e.json (prepare_cmip6.py uses the same file)
#   2. daily means vs day wap, regridding undone (the setting of the trajectory runs)
#   3. the same without undoing it (shows what the reconstruction changes)
# Submit from the repo root:
#   mkdir -p /homedata/$USER/omega_check/logs && sbatch tools/omega/run_omega_cmip7_cnrm.slurm
# ---------------------------------------------------------------------------
set -u
SRC="${SLURM_SUBMIT_DIR:-$(pwd)}/tools/omega"
PYTHON="${CONDA_ENV:-/homedata/${USER}/conda/thesis}/bin/python"
export CMIP_ERA=7 CMIP7_ROOT="${CMIP7_ROOT:-/bdd/CMIP7}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MPLBACKEND=Agg

MODEL=CNRM-ESM2-1e; EXP=esm-hist; MEMBER=r6i1p1f1
START=${START:-2000-06-01}; END=${END:-2000-08-31}
OUT=/homedata/${USER}/omega_check/results/${MODEL}
JSON=${OUT}/regrid/regrid_${MODEL}.json
mkdir -p "${OUT}/regrid" "${OUT}/regridded_as_archived"
echo "=== ${MODEL} ${EXP} ${MEMBER} ${START} .. ${END} (CMIP7, ${CMIP7_ROOT}) on $(hostname), $(date)"
"${PYTHON}" -c "import sys; sys.path.insert(0, '${SRC}'); import omega_check_cnrm, cmip7_paths; print('omega_check_cnrm', omega_check_cnrm.__version__)" \
  || { echo "=== cannot import the omega scripts with ${PYTHON}"; exit 1; }

step () {   # step <label> <command ...>: run and report, never stop the job
  local label=$1; shift
  echo "--- ${label}   ($(date +%H:%M))"
  if "$@"; then echo "=== ${label} done"; return 0
  else echo "=== ${label} FAILED"; return 1; fi
}
OC=("${PYTHON}" "${SRC}/omega_check_cnrm.py" "${MODEL}" --exp ${EXP} --member ${MEMBER})

[ -f "${JSON}" ] || step "regrid check" "${OC[@]}" --regrid-check --outdir "${OUT}/regrid"
[ -f "${JSON}" ] && step "daily means vs day wap, regridding undone" \
    "${OC[@]}" --daily --unregrid "${JSON}" --start ${START} --end ${END} --outdir "${OUT}"
step "daily means vs day wap, regridded as archived" \
    "${OC[@]}" --daily --start ${START} --end ${END} --outdir "${OUT}/regridded_as_archived"
echo "=== ${MODEL} finished $(date)"
