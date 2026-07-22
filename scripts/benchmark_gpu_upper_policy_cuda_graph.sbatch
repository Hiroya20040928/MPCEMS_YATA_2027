#!/usr/bin/env bash
#SBATCH --job-name=solar-cuda-placeholder
set -euo pipefail
exec bash "$(dirname "$0")/release_placeholder_job.sh" cuda_graph_benchmark "$@"
