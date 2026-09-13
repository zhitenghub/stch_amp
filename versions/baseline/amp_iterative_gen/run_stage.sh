#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
REPOSITORY_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
  printf '%s\n' \
    "Usage: $0 {data|property-data|vae|property-pretrain|properties|generate} experiment_NN" \
    "" \
    "Run one stage after activating the iter environment."
}

if (($# == 1)) && [[ "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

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
OUTPUT_ROOT="${REPOSITORY_DIR}/outputs/${EXPERIMENT_NAME}"
export AMP_OUTPUT_ROOT="${OUTPUT_ROOT}"

case "$1" in
  data)
    MODULE_NAME="amp_iterative_gen.prepare_data"
    MODULE_ARGS=(
      build
      --uniref "${PROJECT_DIR}/data/raw/pretraining/uniref-cropped.csv"
      --ampsphere "${PROJECT_DIR}/data/raw/pretraining/AMPSphere_v.2021-03.faa.gz"
      --output-dir "${PROJECT_DIR}/data/processed/pretraining"
      --min-length 1
      --max-length 40
    )
    STAGE_OUTPUT=""
    ;;
  property-data)
    MODULE_NAME="amp_iterative_gen.prepare_property_data"
    CONFIG_PATH="${SCRIPT_DIR}/configs/property_data.json"
    MODULE_ARGS=(build --config "${CONFIG_PATH}")
    STAGE_OUTPUT=""
    ;;
  vae)
    MODULE_NAME="amp_iterative_gen.train"
    CONFIG_PATH="${SCRIPT_DIR}/configs/pretrain_vae.json"
    MODULE_ARGS=(--config "${CONFIG_PATH}")
    STAGE_OUTPUT="${OUTPUT_ROOT}/training/vae"
    ;;
  property-pretrain)
    MODULE_NAME="amp_iterative_gen.predictors.pretrain_encoder"
    CONFIG_PATH="${SCRIPT_DIR}/configs/pretrain_properties.json"
    MODULE_ARGS=(--config "${CONFIG_PATH}")
    STAGE_OUTPUT="${OUTPUT_ROOT}/training/property_pretraining"
    ;;
  properties)
    MODULE_NAME="amp_iterative_gen.train_properties"
    CONFIG_PATH="${SCRIPT_DIR}/configs/property_model.json"
    MODULE_ARGS=(--config "${CONFIG_PATH}")
    STAGE_OUTPUT="${OUTPUT_ROOT}/training/properties"
    ;;
  generate)
    MODULE_NAME="amp_iterative_gen.gen_iter"
    CONFIG_PATH="${SCRIPT_DIR}/configs/iterative_generation.json"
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
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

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
  prepared_count=0
  for path in \
    "${PROJECT_DIR}/data/processed/pretraining/ampsphere_short.csv" \
    "${PROJECT_DIR}/data/processed/pretraining/short_peptides.csv" \
    "${PROJECT_DIR}/data/processed/pretraining/short_peptides.json"; do
    if [[ -f "${path}" ]]; then
      prepared_count=$((prepared_count + 1))
    fi
  done
  if ((prepared_count == 3)); then
    if ! python -c \
      'import json,sys; p=json.load(open(sys.argv[1], encoding="utf-8")); sys.exit(0 if p.get("filters", {}).get("maximum_length") == 40 else 1)' \
      "${PROJECT_DIR}/data/processed/pretraining/short_peptides.json"; then
      printf '%s\n' \
        'Prepared peptide data does not use the required 1-40 aa domain.' \
        'Move the three derived files to backup, then rerun the data stage.' >&2
      exit 1
    fi
    printf 'Prepared short-peptide data already exists: %s\n' \
      "${PROJECT_DIR}/data/processed/pretraining"
    exit 0
  fi
  if ((prepared_count != 0)); then
    printf '%s\n' \
      'Short-peptide preparation is incomplete; do not overwrite partial data.' >&2
    exit 1
  fi
  for source in \
    "${PROJECT_DIR}/data/raw/pretraining/uniref-cropped.csv" \
    "${PROJECT_DIR}/data/raw/pretraining/AMPSphere_v.2021-03.faa.gz"; do
    if [[ ! -f "${source}" ]]; then
      printf 'Required data-preparation input is missing: %s\n' "${source}" >&2
      exit 1
    fi
  done
elif [[ "$1" == "property-data" ]]; then
  property_count=0
  for path in \
    "${PROJECT_DIR}/data/processed/properties/mic.csv" \
    "${PROJECT_DIR}/data/processed/properties/hc50.csv" \
    "${PROJECT_DIR}/data/reports/property_data.json" \
    "${PROJECT_DIR}/data/reports/label_conflicts.csv" \
    "${PROJECT_DIR}/data/splits/qmap_split_0.csv" \
    "${PROJECT_DIR}/data/splits/qmap_split_1.csv" \
    "${PROJECT_DIR}/data/splits/qmap_split_2.csv" \
    "${PROJECT_DIR}/data/splits/qmap_split_3.csv" \
    "${PROJECT_DIR}/data/splits/qmap_split_4.csv"; do
    [[ -f "${path}" ]] && property_count=$((property_count + 1))
  done
  if ((property_count == 9)); then
    printf 'Prepared property data already exists: %s\n' \
      "${PROJECT_DIR}/data/processed/properties"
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
    "${PROJECT_DIR}/data/raw/properties/qmap/dbaasp.json" \
    "${PROJECT_DIR}/data/raw/properties/qmap/benchmark_split_0.json" \
    "${PROJECT_DIR}/data/raw/properties/qmap/benchmark_split_1.json" \
    "${PROJECT_DIR}/data/raw/properties/qmap/benchmark_split_2.json" \
    "${PROJECT_DIR}/data/raw/properties/qmap/benchmark_split_3.json" \
    "${PROJECT_DIR}/data/raw/properties/qmap/benchmark_split_4.json"; do
    [[ -f "${path}" ]] && qmap_count=$((qmap_count + 1))
  done
  if ((qmap_count == 0)); then
    python -m amp_iterative_gen.prepare_property_data download \
      --config "${CONFIG_PATH}"
  elif ((qmap_count != 6)); then
    printf '%s\n' \
      'QMAP download is incomplete; restore all six fixed-revision files.' >&2
    exit 1
  fi
fi
exec python -m "${MODULE_NAME}" "${MODULE_ARGS[@]}"
