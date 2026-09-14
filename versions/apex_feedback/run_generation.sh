#!/usr/bin/env bash
set -euo pipefail

VERSION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${CONDA_DEFAULT_ENV:-}" != iter ]]; then
  printf 'Activate the existing environment: conda activate iter\n' >&2
  exit 1
fi
export PYTHONPATH="${VERSION_DIR}"
export PYTHONDONTWRITEBYTECODE=1
# Use all four local GPUs by default.  Override this before launch, for example:
# CUDA_VISIBLE_DEVICES=1,3 bash versions/apex_feedback/run_generation.sh experiment_apex_01
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if [[ "$#" == 1 && "$1" == --check ]]; then
  exec python -B -m amp_iterative_gen.generation.pipeline --check
fi
SMOKE_ARGS=()
if [[ "${1:-}" == --smoke ]]; then
  SMOKE_ARGS=(--smoke)
  shift
fi
if [[ "$#" != 1 || ! "$1" =~ ^experiment_[a-zA-Z0-9_]+$ ]]; then
  printf 'Usage: bash %s {--check|[--smoke] experiment_NAME}\n' "$0" >&2
  exit 2
fi
exec python -B -m amp_iterative_gen.generation.pipeline \
  --output "${VERSION_DIR}/outputs/$1" "${SMOKE_ARGS[@]}"
