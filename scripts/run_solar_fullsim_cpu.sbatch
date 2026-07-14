#!/usr/bin/env bash
#SBATCH --job-name=solar-fullsim
#SBATCH --partition=lab_gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=solar_fullsim_%j.log
#SBATCH --error=solar_fullsim_%j.log

set -euo pipefail

PROFILE=${1:-project_packages/bwsc2025_fitted_mle13_grounded_segmented/profile_mle15_fastest_certified.yaml}
PYTHON_BIN=${PYTHON_BIN:-$HOME/.venvs/solar-mpc/bin/python}
CERT_WORKERS=${CERT_WORKERS:-${SLURM_CPUS_PER_TASK:-1}}

export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

test -x "$PYTHON_BIN"
test -f "$PROFILE"

"$PYTHON_BIN" -u scripts/solar_sim.py \
  --profile_yaml "$PROFILE" \
  --upper_cert_workers "$CERT_WORKERS"
