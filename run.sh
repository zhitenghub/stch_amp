#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
REPOSITORY_DIR="$(cd -- "${PROJECT_DIR}/.." && pwd)"
OUTPUTS_DIR="${PROJECT_DIR}/outputs"
VAE_CONFIG="${PROJECT_DIR}/configs/pretrain_uniref.json"
PROPERTY_CONFIG="${PROJECT_DIR}/configs/property_model.json"
SMOKE_CONFIG="${PROJECT_DIR}/configs/smoke.json"
NSGA_CONFIG="${PROJECT_DIR}/configs/iterative_nsga2.json"

RUN_TESTS=0
RUN_SMOKE=0
RUN_AUDIT=0
DRY_RUN=0
EXPERIMENT_NAME=""

usage() {
  printf '%s\n' \
    "Usage: $0 [--experiment NAME] [--with-tests] [--with-smoke] [--with-audit] [--dry-run]" \
    "" \
    "Runs Transformer-VAE pretraining, Activity/HC50 predictor training and the formal" \
    "NSGA-II workflow. Without --experiment, the next experiment_NN is selected."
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
    --with-smoke)
      RUN_SMOKE=1
      ;;
    --with-audit)
      RUN_AUDIT=1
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

for required in \
  "${VAE_CONFIG}" \
  "${PROPERTY_CONFIG}" \
  "${NSGA_CONFIG}" \
  "${PROJECT_DIR}/data/uniref-cropped.csv" \
  "${PROJECT_DIR}/data/EC.csv" \
  "${PROJECT_DIR}/data/EF.csv" \
  "${PROJECT_DIR}/data/ES.csv" \
  "${PROJECT_DIR}/data/KP.csv" \
  "${PROJECT_DIR}/data/PA.csv" \
  "${PROJECT_DIR}/data/SA.csv" \
  "${PROJECT_DIR}/external/hemopi2/Dataset/cross_val_dataset.csv" \
  "${PROJECT_DIR}/external/hemopi2/Dataset/independent_dataset.csv"; do
  if [[ ! -f "${required}" ]]; then
    printf 'Required input is missing: %s\n' "${required}" >&2
    exit 1
  fi
done

if ((RUN_SMOKE == 1)) && [[ ! -f "${SMOKE_CONFIG}" ]]; then
  printf 'Smoke config is missing: %s\n' "${SMOKE_CONFIG}" >&2
  exit 1
fi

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

if ((DRY_RUN == 0)); then
  if [[ -d "${OUTPUT_ROOT}" ]] && [[ -n "$(find "${OUTPUT_ROOT}" -mindepth 1 -print -quit)" ]]; then
    printf 'Fresh output directory required; it is already non-empty: %s\n' \
      "${OUTPUT_ROOT}" >&2
    exit 1
  fi
fi

cd "${REPOSITORY_DIR}"

if ((RUN_TESTS == 1)); then
  run_command "${PROJECT_DIR}/validation/run_tests.sh"
fi

if ((DRY_RUN == 0)); then
  if [[ -d "${OUTPUT_ROOT}" ]] && [[ -n "$(find "${OUTPUT_ROOT}" -mindepth 1 -print -quit)" ]]; then
    printf 'Output directory changed during validation: %s\n' "${OUTPUT_ROOT}" >&2
    exit 1
  fi
  mkdir -p "${OUTPUT_ROOT}/intermediate/reproducibility"
  printf '%s\n' "${EXPERIMENT_NAME}" > \
    "${OUTPUT_ROOT}/intermediate/reproducibility/experiment_name.txt"
  printf '%s\n' "${OUTPUT_ROOT}" > \
    "${OUTPUT_ROOT}/intermediate/reproducibility/output_root.txt"
  cd "${PROJECT_DIR}"
  conda list --json > \
    "${OUTPUT_ROOT}/intermediate/reproducibility/conda_packages.json"
  checksum_inputs=(
    configs/pretrain_uniref.json
    configs/property_model.json
    configs/iterative_nsga2.json
    data/uniref-cropped.csv
    data/EC.csv data/EF.csv data/ES.csv data/KP.csv data/PA.csv data/SA.csv
    external/hemopi2/Dataset/cross_val_dataset.csv
    external/hemopi2/Dataset/independent_dataset.csv
  )
  if ((RUN_SMOKE == 1)); then
    checksum_inputs+=(configs/smoke.json)
  fi
  sha256sum "${checksum_inputs[@]}" > \
    "${OUTPUT_ROOT}/intermediate/reproducibility/input_checksums.sha256"
  config_snapshot_dir="${OUTPUT_ROOT}/intermediate/reproducibility/input_configs"
  mkdir -p "${config_snapshot_dir}"
  cp "${VAE_CONFIG}" "${config_snapshot_dir}/pretrain_uniref.json"
  cp "${PROPERTY_CONFIG}" "${config_snapshot_dir}/property_model.json"
  cp "${NSGA_CONFIG}" "${config_snapshot_dir}/iterative_nsga2.json"
  if ((RUN_SMOKE == 1)); then
    cp "${SMOKE_CONFIG}" "${config_snapshot_dir}/smoke.json"
  fi
  cd "${REPOSITORY_DIR}"
fi

if ((RUN_AUDIT == 1)); then
  run_command python -m amp_iterative_gen.validation.audit_uniref \
    "${PROJECT_DIR}/data/uniref-cropped.csv" \
    --output "${OUTPUT_ROOT}/intermediate/data_audit/uniref_quality.json"
fi

run_command python -m amp_iterative_gen.train \
  --config "${VAE_CONFIG}"

run_command python -m amp_iterative_gen.train_properties \
  --config "${PROPERTY_CONFIG}"

if ((RUN_SMOKE == 1)); then
  run_command "${PROJECT_DIR}/validation/run_smoke.sh" "${SMOKE_CONFIG}"
fi

run_command python -m amp_iterative_gen.gen_iter \
  --config "${NSGA_CONFIG}"

if ((DRY_RUN == 1)); then
  printf 'Dry run completed; no training command was executed.\n'
else
  printf 'Full reproduction completed: %s\n' "${OUTPUT_ROOT}"
fi
