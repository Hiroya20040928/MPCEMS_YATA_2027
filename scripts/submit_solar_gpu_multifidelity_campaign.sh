#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/release_placeholder_job.sh" gpu_multifidelity_submission "$@"
