#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPOSITORY_DIR="$(cd -- "${PROJECT_DIR}/.." && pwd)"

export PYTHONHASHSEED="${PYTHONHASHSEED:-20260716}"
export TF_DETERMINISTIC_OPS="${TF_DETERMINISTIC_OPS:-1}"
export TF_CUDNN_DETERMINISTIC="${TF_CUDNN_DETERMINISTIC:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ "${CONDA_DEFAULT_ENV:-}" != "iter" ]]; then
  printf 'Activate the iter environment first: conda activate iter\n' >&2
  exit 1
fi

cd "${REPOSITORY_DIR}"
python -m pytest -q "${PROJECT_DIR}/validation"

export RUN_EXTERNAL_PREDICTOR_SMOKE=1
export HEMOPI2_PYTHON="/data/zzt/app/venvs/amp_hemopi2/bin/python"
export TOXINPRED3_PYTHON="/data/zzt/app/venvs/amp_toxinpred3/bin/python"
python -m pytest -q \
  "${PROJECT_DIR}/validation/test_external_predictors.py" \
  -k real_external_predictors_smoke
