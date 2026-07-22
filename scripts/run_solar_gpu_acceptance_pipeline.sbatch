#!/usr/bin/env bash
#SBATCH --job-name=solar-accept-placeholder
set -euo pipefail
exec bash "$(dirname "$0")/release_placeholder_job.sh" gpu_acceptance_pipeline "$@"
