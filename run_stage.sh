#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
REPOSITORY_DIR="$(cd -- "${PROJECT_DIR}/.." && pwd)"

usage() {
  printf 'Usage: %s {vae|properties|generate} experiment_NN\n' "$0"
}

if (($# != 2)); then
  usage >&2
  exit 2
fi

EXPERIMENT_NAME="$2"
if [[ ! "${EXPERIMENT_NAME}" =~ ^experiment_[0-9]+$ ]]; then
  printf 'Invalid experiment name: %s\n' "${EXPERIMENT_NAME}" >&2
  usage >&2
  exit 2
fi
OUTPUT_ROOT="${PROJECT_DIR}/outputs/${EXPERIMENT_NAME}"
export AMP_OUTPUT_ROOT="${OUTPUT_ROOT}"

case "$1" in
  vae)
    MODULE_NAME="amp_iterative_gen.train"
    CONFIG_PATH="${PROJECT_DIR}/configs/pretrain_uniref.json"
    STAGE_OUTPUT="${OUTPUT_ROOT}/training/vae"
    ;;
  properties)
    MODULE_NAME="amp_iterative_gen.train_properties"
    CONFIG_PATH="${PROJECT_DIR}/configs/property_model.json"
    STAGE_OUTPUT="${OUTPUT_ROOT}/training/properties"
    ;;
  generate)
    MODULE_NAME="amp_iterative_gen.gen_iter"
    CONFIG_PATH="${PROJECT_DIR}/configs/iterative_nsga2.json"
    STAGE_OUTPUT="${OUTPUT_ROOT}/generation"
    ;;
  *)
    printf 'Unknown stage: %s\n' "$1" >&2
    usage >&2
    exit 2
    ;;
esac

export PYTHONHASHSEED="${PYTHONHASHSEED:-20260716}"
export TF_DETERMINISTIC_OPS="${TF_DETERMINISTIC_OPS:-1}"
export TF_CUDNN_DETERMINISTIC="${TF_CUDNN_DETERMINISTIC:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ "${CONDA_DEFAULT_ENV:-}" != "iter" ]]; then
  printf 'Activate the iter environment first: conda activate iter\n' >&2
  exit 1
fi

if ! command -v python >/dev/null 2>&1; then
  printf 'python was not found in the active iter environment.\n' >&2
  exit 1
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
  printf 'Required config is missing: %s\n' "${CONFIG_PATH}" >&2
  exit 1
fi

if [[ -d "${STAGE_OUTPUT}" ]] && \
   [[ -n "$(find "${STAGE_OUTPUT}" -mindepth 1 -print -quit)" ]]; then
  printf 'Stage output is already non-empty: %s\n' "${STAGE_OUTPUT}" >&2
  exit 1
fi

printf 'Experiment output: %s\n' "${OUTPUT_ROOT}"

cd "${REPOSITORY_DIR}"
exec python -m "${MODULE_NAME}" \
  --config "${CONFIG_PATH}"
