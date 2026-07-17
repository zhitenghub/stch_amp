#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
REPOSITORY_DIR="$(cd -- "${PROJECT_DIR}/.." && pwd)"

usage() {
  printf 'Usage: %s {vae|mic|generate}\n' "$0"
}

if (($# != 1)); then
  usage >&2
  exit 2
fi

case "$1" in
  vae)
    MODULE_NAME="amp_iterative_gen.train"
    CONFIG_PATH="${PROJECT_DIR}/configs/pretrain_uniref.json"
    ;;
  mic)
    MODULE_NAME="amp_iterative_gen.train_mic"
    CONFIG_PATH="${PROJECT_DIR}/configs/mic_cnn.json"
    ;;
  generate)
    MODULE_NAME="amp_iterative_gen.gen_iter"
    CONFIG_PATH="${PROJECT_DIR}/configs/iterative_nsga2.json"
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

if ! command -v conda >/dev/null 2>&1; then
  printf 'conda was not found on PATH.\n' >&2
  exit 1
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
  printf 'Required config is missing: %s\n' "${CONFIG_PATH}" >&2
  exit 1
fi

cd "${REPOSITORY_DIR}"
exec conda run --no-capture-output -n iter python -m "${MODULE_NAME}" \
  --config "${CONFIG_PATH}"
