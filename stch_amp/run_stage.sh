#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPOSITORY_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
  printf '%s\n' \
    "Usage: $0 {data|property-data|vae|properties|generate} experiment_NN [--predictor-run PATH]" \
    "" \
    "Run one stage after activating the iter environment."
}

if (($# == 1)) && [[ "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

if (($# != 2 && $# != 4)); then
  usage >&2
  exit 2
fi

EXPERIMENT_NAME="$2"
if [[ ! "${EXPERIMENT_NAME}" =~ ^experiment_[0-9]+$ ]]; then
  printf 'Invalid experiment name: %s\n' "${EXPERIMENT_NAME}" >&2
  usage >&2
  exit 2
fi
OUTPUT_ROOT="${REPOSITORY_DIR}/outputs/${EXPERIMENT_NAME}"
export AMP_OUTPUT_ROOT="${OUTPUT_ROOT}"
PREDICTOR_RUN=""
if (($# == 4)); then
  if [[ "$3" != "--predictor-run" || "$1" != "properties" ]]; then
    usage >&2
    exit 2
  fi
  PREDICTOR_RUN="$4"
  [[ "${PREDICTOR_RUN}" = /* ]] || PREDICTOR_RUN="${PROJECT_DIR}/${PREDICTOR_RUN}"
fi

case "$1" in
  data)
    STAGE_OUTPUT=""
    ;;
  property-data)
    MODULE_NAME="stch_amp.prepare_property_data"
    CONFIG_PATH="${SCRIPT_DIR}/configs/property_data.json"
    MODULE_ARGS=(build --config "${CONFIG_PATH}")
    STAGE_OUTPUT=""
    ;;
  vae)
    MODULE_NAME="stch_amp.train"
    CONFIG_PATH="${SCRIPT_DIR}/configs/pretrain_vae.json"
    MODULE_ARGS=(--config "${CONFIG_PATH}")
    STAGE_OUTPUT="${OUTPUT_ROOT}/training/vae"
    ;;
  properties)
    CONFIG_PATH="${SCRIPT_DIR}/configs/iterative_generation.json"
    STAGE_OUTPUT="${OUTPUT_ROOT}/training/properties"
    ;;
  generate)
    MODULE_NAME="stch_amp.gen_iter"
    CONFIG_PATH="${OUTPUT_ROOT}/intermediate/reproducibility/input_configs/iterative_generation.json"
    MODULE_ARGS=(--config "${CONFIG_PATH}")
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
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

if [[ "${CONDA_DEFAULT_ENV:-}" != "iter" ]]; then
  printf 'Activate the iter environment first: conda activate iter\n' >&2
  exit 1
fi

if ! command -v python >/dev/null 2>&1; then
  printf 'python was not found in the active iter environment.\n' >&2
  exit 1
fi

if [[ -n "${CONFIG_PATH:-}" ]] && [[ ! -f "${CONFIG_PATH}" ]]; then
  printf 'Required config is missing: %s\n' "${CONFIG_PATH}" >&2
  exit 1
fi

if [[ "$1" == "data" ]]; then
  for source in \
    "${PROJECT_DIR}/data/pretraining/uniref-cropped.csv"; do
    if [[ ! -f "${source}" ]]; then
      printf 'Required training input is missing: %s\n' "${source}" >&2
      exit 1
    fi
  done
  printf 'UniRef initial pretraining input verified.\n'
  exit 0
elif [[ "$1" == "property-data" ]]; then
  property_count=0
  for path in \
    "${PROJECT_DIR}/data/property_predictor/labels/mic.csv" \
    "${PROJECT_DIR}/data/property_predictor/labels/hc50.csv" \
    "${PROJECT_DIR}/data/property_predictor/reports/property_data.json" \
    "${PROJECT_DIR}/data/property_predictor/reports/label_conflicts.csv" \
    "${PROJECT_DIR}/data/property_predictor/splits/qmap_split_0.csv" \
    "${PROJECT_DIR}/data/property_predictor/splits/qmap_split_1.csv" \
    "${PROJECT_DIR}/data/property_predictor/splits/qmap_split_2.csv" \
    "${PROJECT_DIR}/data/property_predictor/splits/qmap_split_3.csv" \
    "${PROJECT_DIR}/data/property_predictor/splits/qmap_split_4.csv"; do
    [[ -f "${path}" ]] && property_count=$((property_count + 1))
  done
  if ((property_count == 9)); then
    printf 'Prepared property data already exists: %s\n' \
      "${PROJECT_DIR}/data/property_predictor/labels"
    exit 0
  fi
  if ((property_count != 0)); then
    printf '%s\n' \
      'Property-data preparation is incomplete; do not overwrite partial data.' >&2
    exit 1
  fi
elif [[ -d "${STAGE_OUTPUT}" ]] && \
   [[ -n "$(find "${STAGE_OUTPUT}" -mindepth 1 -print -quit)" ]]; then
  printf 'Stage output is already non-empty: %s\n' "${STAGE_OUTPUT}" >&2
  exit 1
fi

printf 'Experiment output: %s\n' "${OUTPUT_ROOT}"
printf 'CUDA visible devices: %s\n' "${CUDA_VISIBLE_DEVICES}"

cd "${REPOSITORY_DIR}"
if [[ "$1" == "property-data" ]]; then
  qmap_count=0
  for path in \
    "${PROJECT_DIR}/data/property_predictor/qmap/dbaasp.json" \
    "${PROJECT_DIR}/data/property_predictor/qmap/benchmark_split_0.json" \
    "${PROJECT_DIR}/data/property_predictor/qmap/benchmark_split_1.json" \
    "${PROJECT_DIR}/data/property_predictor/qmap/benchmark_split_2.json" \
    "${PROJECT_DIR}/data/property_predictor/qmap/benchmark_split_3.json" \
    "${PROJECT_DIR}/data/property_predictor/qmap/benchmark_split_4.json"; do
    [[ -f "${path}" ]] && qmap_count=$((qmap_count + 1))
  done
  if ((qmap_count == 0)); then
    python -m stch_amp.prepare_property_data download \
      --config "${CONFIG_PATH}"
  elif ((qmap_count != 6)); then
    printf '%s\n' \
      'QMAP download is incomplete; restore all six fixed-revision files.' >&2
    exit 1
  fi
fi
if [[ "$1" == "properties" ]]; then
  python - "${PREDICTOR_RUN}" "${OUTPUT_ROOT}" "${CONFIG_PATH}" "${SCRIPT_DIR}" <<'PY'
import sys
from pathlib import Path
from stch_amp.config_io import prepare_predictor_run
configs = Path(sys.argv[4]) / "configs"
print(prepare_predictor_run(sys.argv[1] or None, *sys.argv[2:4], write=True,
    vae_config=configs / "pretrain_vae.json", activity_config=configs / "measured_activity.json",
    property_config=configs / "property_model.json"))
PY
  if [[ -z "${PREDICTOR_RUN}" ]]; then
    exec python -m stch_amp.train_properties \
      --config "${OUTPUT_ROOT}/intermediate/reproducibility/input_configs/property_model.json"
  fi
  exit 0
fi
exec python -m "${MODULE_NAME}" "${MODULE_ARGS[@]}"
