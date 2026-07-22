#!/usr/bin/env bash
#SBATCH --job-name=solar-id-placeholder
set -euo pipefail
exec bash "$(dirname "$0")/release_placeholder_job.sh" slurm_identification "$@"
