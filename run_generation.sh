#!/usr/bin/env bash
set -euo pipefail

BASELINE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if (($# != 1)); then
  printf 'Usage: bash %s {--check|experiment_NAME}\n' "$0" >&2
  exit 2
fi
cd "${BASELINE_DIR}"
sha256sum --check --quiet records/current_source.sha256
sha256sum --check --quiet records/current_shared_assets.sha256
if [[ "$1" == '--check' ]]; then
  printf 'Baseline source and shared assets verified. No generation started.\n'
  exit 0
fi
if [[ ! "$1" =~ ^experiment_[a-zA-Z0-9_]+$ ]]; then
  printf 'Use an experiment_ name containing only letters, digits, and underscores.\n' >&2
  exit 2
fi
if [[ "${CONDA_DEFAULT_ENV:-}" != 'iter' ]]; then
  printf 'Activate the existing environment first: conda activate iter\n' >&2
  exit 1
fi
export AMP_OUTPUT_ROOT="${BASELINE_DIR}/runs/$1"
mkdir -p "${BASELINE_DIR}/runs"
# mkdir without -p refuses an existing experiment, including an empty one.
mkdir -- "${AMP_OUTPUT_ROOT}"
cp generation_config.json "${AMP_OUTPUT_ROOT}/generation_config.json"
export PYTHONPATH="${BASELINE_DIR}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED="${PYTHONHASHSEED:-20260716}"
export TF_DETERMINISTIC_OPS="${TF_DETERMINISTIC_OPS:-1}"
export TF_CUDNN_DETERMINISTIC="${TF_CUDNN_DETERMINISTIC:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec python -B -m stch_amp.gen_iter --config "${AMP_OUTPUT_ROOT}/generation_config.json"
