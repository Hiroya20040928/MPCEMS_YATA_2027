#!/usr/bin/env bash
set -euo pipefail

role="${1:?placeholder role is required}"
shift
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON_BIN:-python3}" "${script_dir}/release_placeholder.py" --role "${role}" "$@"
