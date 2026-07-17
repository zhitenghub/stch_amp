#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
REPOSITORY_DIR="$(cd -- "${PROJECT_DIR}/.." && pwd)"
OUTPUT_ROOT="${PROJECT_DIR}/outputs/full_repro_20260716"
VAE_CONFIG="${PROJECT_DIR}/configs/pretrain_uniref.json"
MIC_CONFIG="${PROJECT_DIR}/configs/mic_cnn.json"
SMOKE_CONFIG="${PROJECT_DIR}/configs/smoke.json"
NSGA_CONFIG="${PROJECT_DIR}/configs/iterative_nsga2.json"

RUN_TESTS=0
RUN_SMOKE=0
RUN_AUDIT=0
DRY_RUN=0

usage() {
  printf '%s\n' \
    "Usage: $0 [--with-tests] [--with-smoke] [--with-audit] [--dry-run]" \
    "" \
    "Runs VAE pretraining, MIC-CNN training and the formal iterative" \
    "NSGA-II workflow. Validation runs only when requested."
}

while (($#)); do
  case "$1" in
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
  "${MIC_CONFIG}" \
  "${NSGA_CONFIG}" \
  "${PROJECT_DIR}/data/uniref-cropped.csv"; do
  if [[ ! -f "${required}" ]]; then
    printf 'Required input is missing: %s\n' "${required}" >&2
    exit 1
  fi
done

if ((RUN_SMOKE == 1)) && [[ ! -f "${SMOKE_CONFIG}" ]]; then
  printf 'Smoke config is missing: %s\n' "${SMOKE_CONFIG}" >&2
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  printf 'conda was not found on PATH.\n' >&2
  exit 1
fi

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
  mkdir -p "${OUTPUT_ROOT}/reproducibility"
  cd "${PROJECT_DIR}"
  conda list -n iter --json > \
    "${OUTPUT_ROOT}/reproducibility/conda_packages.json"
  checksum_inputs=(
    configs/pretrain_uniref.json
    configs/mic_cnn.json
    configs/iterative_nsga2.json
    data/uniref-cropped.csv
    data/EC.csv data/EF.csv data/ES.csv data/KP.csv data/PA.csv data/SA.csv
  )
  if ((RUN_SMOKE == 1)); then
    checksum_inputs+=(configs/smoke.json)
  fi
  sha256sum "${checksum_inputs[@]}" > \
    "${OUTPUT_ROOT}/reproducibility/input_checksums.sha256"
  config_snapshot_dir="${OUTPUT_ROOT}/reproducibility/input_configs"
  mkdir -p "${config_snapshot_dir}"
  cp "${VAE_CONFIG}" "${config_snapshot_dir}/pretrain_uniref.json"
  cp "${MIC_CONFIG}" "${config_snapshot_dir}/mic_cnn.json"
  cp "${NSGA_CONFIG}" "${config_snapshot_dir}/iterative_nsga2.json"
  if ((RUN_SMOKE == 1)); then
    cp "${SMOKE_CONFIG}" "${config_snapshot_dir}/smoke.json"
  fi
  cd "${REPOSITORY_DIR}"
fi

if ((RUN_AUDIT == 1)); then
  run_command conda run -n iter python -m amp_iterative_gen.validation.audit_uniref \
    "${PROJECT_DIR}/data/uniref-cropped.csv" \
    --output "${OUTPUT_ROOT}/data_audit/uniref_quality.json"
fi

run_command conda run -n iter python -m amp_iterative_gen.train \
  --config "${VAE_CONFIG}"

run_command conda run -n iter python -m amp_iterative_gen.train_mic \
  --config "${MIC_CONFIG}"

if ((RUN_SMOKE == 1)); then
  run_command "${PROJECT_DIR}/validation/run_smoke.sh" "${SMOKE_CONFIG}"
fi

run_command conda run -n iter python -m amp_iterative_gen.gen_iter \
  --config "${NSGA_CONFIG}"

if ((DRY_RUN == 1)); then
  printf 'Dry run completed; no training command was executed.\n'
else
  printf 'Full reproduction completed: %s\n' "${OUTPUT_ROOT}"
fi
