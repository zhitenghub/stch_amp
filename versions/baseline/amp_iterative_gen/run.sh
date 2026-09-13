#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
REPOSITORY_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
OUTPUTS_DIR="${REPOSITORY_DIR}/outputs"
VAE_CONFIG="${SCRIPT_DIR}/configs/pretrain_vae.json"
PROPERTY_PRETRAIN_CONFIG="${SCRIPT_DIR}/configs/pretrain_properties.json"
PROPERTY_DATA_CONFIG="${SCRIPT_DIR}/configs/property_data.json"
PROPERTY_CONFIG="${SCRIPT_DIR}/configs/property_model.json"
GENERATION_CONFIG="${SCRIPT_DIR}/configs/iterative_generation.json"
RAW_UNIREF="${PROJECT_DIR}/data/raw/pretraining/uniref-cropped.csv"
RAW_AMPSPHERE="${PROJECT_DIR}/data/raw/pretraining/AMPSphere_v.2021-03.faa.gz"
AMPSPHERE_SHORT="${PROJECT_DIR}/data/processed/pretraining/ampsphere_short.csv"
SHORT_PEPTIDES="${PROJECT_DIR}/data/processed/pretraining/short_peptides.csv"
SHORT_PEPTIDES_METADATA="${PROJECT_DIR}/data/processed/pretraining/short_peptides.json"
QMAP_DIR="${PROJECT_DIR}/data/raw/properties/qmap"
PROPERTY_MIC="${PROJECT_DIR}/data/processed/properties/mic.csv"
PROPERTY_HC50="${PROJECT_DIR}/data/processed/properties/hc50.csv"
PROPERTY_REPORT="${PROJECT_DIR}/data/reports/property_data.json"
PROPERTY_CONFLICTS="${PROJECT_DIR}/data/reports/label_conflicts.csv"

RUN_TESTS=0
DRY_RUN=0
EXPERIMENT_NAME=""

usage() {
  printf '%s\n' \
    "Usage: $0 [--experiment NAME] [--with-tests] [--dry-run]" \
    "" \
    "Prepares short-peptide and QMAP property data, trains the VAE and" \
    "MIC/HC50 models, then" \
    "runs iterative Tchebycheff-guided generation. Without --experiment, the" \
    "next experiment_NN is selected."
}

next_experiment_name() {
  local path name suffix number
  local max_number=0
  for path in "${OUTPUTS_DIR}"/experiment_*; do
    [[ -d "${path}" ]] || continue
    name="${path##*/}"
    [[ "${name}" =~ ^experiment_([0-9]+)$ ]] || continue
    suffix="${BASH_REMATCH[1]}"
    number=$((10#${suffix}))
    if ((number > max_number)); then
      max_number=${number}
    fi
  done
  printf 'experiment_%02d' "$((max_number + 1))"
}

while (($#)); do
  case "$1" in
    --experiment)
      if (($# < 2)); then
        printf '%s\n' '--experiment requires a name such as experiment_05.' >&2
        exit 2
      fi
      EXPERIMENT_NAME="$2"
      shift
      ;;
    --with-tests)
      RUN_TESTS=1
      ;;
    --dry-run)
      DRY_RUN=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ -z "${EXPERIMENT_NAME}" ]]; then
  EXPERIMENT_NAME="$(next_experiment_name)"
elif [[ ! "${EXPERIMENT_NAME}" =~ ^experiment_[0-9]+$ ]]; then
  printf 'Invalid experiment name: %s\n' "${EXPERIMENT_NAME}" >&2
  printf '%s\n' 'Use the form experiment_NN, for example experiment_05.' >&2
  exit 2
fi

OUTPUT_ROOT="${OUTPUTS_DIR}/${EXPERIMENT_NAME}"
export AMP_OUTPUT_ROOT="${OUTPUT_ROOT}"

export PYTHONHASHSEED="${PYTHONHASHSEED:-20260716}"
export TF_DETERMINISTIC_OPS="${TF_DETERMINISTIC_OPS:-1}"
export TF_CUDNN_DETERMINISTIC="${TF_CUDNN_DETERMINISTIC:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_command() {
  printf 'Running:'
  printf ' %q' "$@"
  printf '\n'
  if ((DRY_RUN == 0)); then
    "$@"
  fi
}

prepared_file_count() {
  local path
  local count=0
  for path in \
    "${AMPSPHERE_SHORT}" \
    "${SHORT_PEPTIDES}" \
    "${SHORT_PEPTIDES_METADATA}"; do
    if [[ -f "${path}" ]]; then
      count=$((count + 1))
    fi
  done
  printf '%d' "${count}"
}

prepare_short_data() {
  local count
  count="$(prepared_file_count)"
  if ((count == 3)); then
    if ! python -c \
      'import json,sys; p=json.load(open(sys.argv[1], encoding="utf-8")); sys.exit(0 if p.get("filters", {}).get("maximum_length") == 40 else 1)' \
      "${SHORT_PEPTIDES_METADATA}"; then
      printf '%s\n' \
        'Prepared peptide data does not use the required 1-40 aa domain.' \
        'Move the three derived files to backup, then rerun the data stage.' >&2
      exit 1
    fi
    printf 'Prepared short-peptide data: %s\n' \
      "${PROJECT_DIR}/data/processed/pretraining"
    return
  fi
  if ((count != 0)); then
    printf '%s\n' \
      'Short-peptide preparation is incomplete. Keep all three derived files' \
      'or remove each derived file explicitly before rebuilding:' >&2
    printf '  %s\n' \
      "${AMPSPHERE_SHORT}" \
      "${SHORT_PEPTIDES}" \
      "${SHORT_PEPTIDES_METADATA}" >&2
    exit 1
  fi
  if [[ ! -f "${RAW_UNIREF}" ]]; then
    printf 'Required UniRef input is missing: %s\n' "${RAW_UNIREF}" >&2
    exit 1
  fi
  if [[ ! -f "${RAW_AMPSPHERE}" ]]; then
    printf 'Required AMPSphere input is missing: %s\n' "${RAW_AMPSPHERE}" >&2
    printf '%s\n' \
      'Download it explicitly with:' \
      '  python -m amp_iterative_gen.prepare_data download-ampsphere' >&2
    exit 1
  fi
  run_command python -m amp_iterative_gen.prepare_data build \
    --uniref "${RAW_UNIREF}" \
    --ampsphere "${RAW_AMPSPHERE}" \
    --output-dir "${PROJECT_DIR}/data/processed/pretraining" \
    --min-length 1 \
    --max-length 40
}

property_file_count() {
  local path
  local count=0
  for path in \
    "${PROPERTY_MIC}" \
    "${PROPERTY_HC50}" \
    "${PROPERTY_REPORT}" \
    "${PROPERTY_CONFLICTS}" \
    "${PROJECT_DIR}/data/splits/qmap_split_0.csv" \
    "${PROJECT_DIR}/data/splits/qmap_split_1.csv" \
    "${PROJECT_DIR}/data/splits/qmap_split_2.csv" \
    "${PROJECT_DIR}/data/splits/qmap_split_3.csv" \
    "${PROJECT_DIR}/data/splits/qmap_split_4.csv"; do
    if [[ -f "${path}" ]]; then
      count=$((count + 1))
    fi
  done
  printf '%d' "${count}"
}

qmap_file_count() {
  local path
  local count=0
  for path in \
    "${QMAP_DIR}/dbaasp.json" \
    "${QMAP_DIR}/benchmark_split_0.json" \
    "${QMAP_DIR}/benchmark_split_1.json" \
    "${QMAP_DIR}/benchmark_split_2.json" \
    "${QMAP_DIR}/benchmark_split_3.json" \
    "${QMAP_DIR}/benchmark_split_4.json"; do
    if [[ -f "${path}" ]]; then
      count=$((count + 1))
    fi
  done
  printf '%d' "${count}"
}

prepare_property_data() {
  local count qmap_count
  count="$(property_file_count)"
  if ((count == 9)); then
    printf 'Prepared property data: %s\n' \
      "${PROJECT_DIR}/data/processed/properties"
    return
  fi
  if ((count != 0)); then
    printf '%s\n' \
      'Property-data preparation is incomplete. Remove each derived file' \
      'explicitly before rebuilding, or restore all nine expected files.' >&2
    exit 1
  fi
  qmap_count="$(qmap_file_count)"
  if ((qmap_count == 0)); then
    run_command python -m amp_iterative_gen.prepare_property_data download \
      --config "${PROPERTY_DATA_CONFIG}"
  elif ((qmap_count != 6)); then
    printf '%s\n' \
      'QMAP download is incomplete; restore all six fixed-revision files.' >&2
    exit 1
  fi
  run_command python -m amp_iterative_gen.prepare_property_data build \
    --config "${PROPERTY_DATA_CONFIG}"
}

for required in \
  "${VAE_CONFIG}" \
  "${PROPERTY_PRETRAIN_CONFIG}" \
  "${PROPERTY_DATA_CONFIG}" \
  "${PROPERTY_CONFIG}" \
  "${GENERATION_CONFIG}" \
  "${PROJECT_DIR}/data/raw/properties/current_mic/EC.csv" \
  "${PROJECT_DIR}/data/raw/properties/current_mic/EF.csv" \
  "${PROJECT_DIR}/data/raw/properties/current_mic/ES.csv" \
  "${PROJECT_DIR}/data/raw/properties/current_mic/KP.csv" \
  "${PROJECT_DIR}/data/raw/properties/current_mic/PA.csv" \
  "${PROJECT_DIR}/data/raw/properties/current_mic/SA.csv" \
  "${PROJECT_DIR}/data/raw/properties/hemopi2/cross_val_dataset.csv" \
  "${PROJECT_DIR}/data/raw/properties/hemopi2/independent_dataset.csv"; do
  if [[ ! -f "${required}" ]]; then
    printf 'Required input is missing: %s\n' "${required}" >&2
    exit 1
  fi
done

if [[ "${CONDA_DEFAULT_ENV:-}" != "iter" ]]; then
  printf 'Activate the iter environment first: conda activate iter\n' >&2
  exit 1
fi

if ! command -v python >/dev/null 2>&1; then
  printf 'python was not found in the active iter environment.\n' >&2
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  printf 'conda was not found; it is required to record the environment.\n' >&2
  exit 1
fi

printf 'Experiment output: %s\n' "${OUTPUT_ROOT}"
printf 'CUDA visible devices: %s\n' "${CUDA_VISIBLE_DEVICES}"

if ((DRY_RUN == 0)); then
  if [[ -d "${OUTPUT_ROOT}" ]] && [[ -n "$(find "${OUTPUT_ROOT}" -mindepth 1 -print -quit)" ]]; then
    printf 'Fresh output directory required; it is already non-empty: %s\n' \
      "${OUTPUT_ROOT}" >&2
    exit 1
  fi
fi

cd "${REPOSITORY_DIR}"

if ((RUN_TESTS == 1)); then
  run_command "${SCRIPT_DIR}/validation/run_tests.sh"
fi

prepare_short_data
prepare_property_data

if ((DRY_RUN == 0)); then
  if [[ "$(prepared_file_count)" != "3" ]]; then
    printf '%s\n' 'Short-peptide data preparation did not produce all outputs.' >&2
    exit 1
  fi
  if [[ "$(property_file_count)" != "9" ]]; then
    printf '%s\n' 'Property-data preparation did not produce all outputs.' >&2
    exit 1
  fi
  if [[ -d "${OUTPUT_ROOT}" ]] && [[ -n "$(find "${OUTPUT_ROOT}" -mindepth 1 -print -quit)" ]]; then
    printf 'Output directory changed during validation: %s\n' "${OUTPUT_ROOT}" >&2
    exit 1
  fi
  mkdir -p "${OUTPUT_ROOT}/intermediate/reproducibility"
  printf '%s\n' "${EXPERIMENT_NAME}" > \
    "${OUTPUT_ROOT}/intermediate/reproducibility/experiment_name.txt"
  printf '%s\n' "${OUTPUT_ROOT}" > \
    "${OUTPUT_ROOT}/intermediate/reproducibility/output_root.txt"
  printf '%s\n' "${CUDA_VISIBLE_DEVICES}" > \
    "${OUTPUT_ROOT}/intermediate/reproducibility/cuda_visible_devices.txt"
  cd "${PROJECT_DIR}"
  conda list --json > \
    "${OUTPUT_ROOT}/intermediate/reproducibility/conda_packages.json"
  checksum_inputs=(
    versions/baseline/amp_iterative_gen/configs/pretrain_vae.json
    versions/baseline/amp_iterative_gen/configs/pretrain_properties.json
    versions/baseline/amp_iterative_gen/configs/property_data.json
    versions/baseline/amp_iterative_gen/configs/property_model.json
    versions/baseline/amp_iterative_gen/configs/iterative_generation.json
    data/raw/properties/qmap/dbaasp.json
    data/processed/pretraining/ampsphere_short.csv
    data/processed/pretraining/short_peptides.csv
    data/processed/pretraining/short_peptides.json
    data/processed/properties/mic.csv
    data/processed/properties/hc50.csv
    data/splits/qmap_split_0.csv
    data/reports/property_data.json
  )
  sha256sum "${checksum_inputs[@]}" > \
    "${OUTPUT_ROOT}/intermediate/reproducibility/input_checksums.sha256"
  config_snapshot_dir="${OUTPUT_ROOT}/intermediate/reproducibility/input_configs"
  mkdir -p "${config_snapshot_dir}"
  cp "${VAE_CONFIG}" "${config_snapshot_dir}/pretrain_vae.json"
  cp "${PROPERTY_PRETRAIN_CONFIG}" \
    "${config_snapshot_dir}/pretrain_properties.json"
  cp "${PROPERTY_DATA_CONFIG}" "${config_snapshot_dir}/property_data.json"
  cp "${PROPERTY_CONFIG}" "${config_snapshot_dir}/property_model.json"
  cp "${GENERATION_CONFIG}" \
    "${config_snapshot_dir}/iterative_generation.json"
  cd "${REPOSITORY_DIR}"
fi

run_command python -m amp_iterative_gen.train \
  --config "${VAE_CONFIG}"

run_command python -m amp_iterative_gen.predictors.pretrain_encoder \
  --config "${PROPERTY_PRETRAIN_CONFIG}"

run_command python -m amp_iterative_gen.train_properties \
  --config "${PROPERTY_CONFIG}"

run_command python -m amp_iterative_gen.gen_iter \
  --config "${GENERATION_CONFIG}"

if ((DRY_RUN == 1)); then
  printf 'Dry run completed; no training command was executed.\n'
else
  printf 'Full reproduction completed: %s\n' "${OUTPUT_ROOT}"
fi
