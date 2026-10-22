#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
OUTPUTS_DIR="${PROJECT_DIR}/outputs"
VAE_CONFIG="${SCRIPT_DIR}/configs/pretrain_vae.json"
PROPERTY_DATA_CONFIG="${SCRIPT_DIR}/configs/property_data.json"
PROPERTY_CONFIG="${SCRIPT_DIR}/configs/property_model.json"
GENERATION_CONFIG="${SCRIPT_DIR}/configs/iterative_generation.json"
ACTIVITY_CONFIG="${SCRIPT_DIR}/configs/measured_activity.json"
RAW_UNIREF="${PROJECT_DIR}/data/pretraining/uniref-cropped.csv"
DBAASP_PATH="${PROJECT_DIR}/data/dbaasp.json"
PROPERTY_FILES=(
  "${PROJECT_DIR}/data/property_predictor/labels/mic.csv"
  "${PROJECT_DIR}/data/property_predictor/labels/hc50.csv"
  "${PROJECT_DIR}/data/property_predictor/labels/mic_official_split.csv"
  "${PROJECT_DIR}/data/property_data.json"
)
ESAMPMIC_DIR="${PROJECT_DIR}/data/property_predictor/esampmic"
ESAMPMIC_INPUTS=("${ESAMPMIC_DIR}"/data/{EC,SA,PA}_X_{train,val,test}_40.csv)

RUN_TESTS=0
DRY_RUN=0
RESUME=0
EXPERIMENT_NAME=""
PREDICTOR_RUN=""
MASTER_SEED=""
FINAL_SEED=194297

usage() {
  printf '%s\n' \
    "Usage: $0 [--experiment NAME] [--predictor-run PATH] [--seed INTEGER] [--generation-config PATH] [--with-tests] [--dry-run] [--resume]" \
    "Run training, iterative generation and final sampling from the best checkpoint." \
    "Without --experiment, the next experiment_NN is selected."
}

next_experiment_name() {
  local path number max_number=0
  for path in "${OUTPUTS_DIR}"/experiment_*; do
    [[ -d "${path}" ]] || continue
    [[ "${path##*/}" =~ ^experiment_([0-9]+)$ ]] || continue
    number=$((10#${BASH_REMATCH[1]}))
    if ((number > max_number)); then
      max_number=${number}
    fi
  done
  printf 'experiment_%02d' "$((max_number + 1))"
}

while (($#)); do
  case "$1" in
    --experiment|--predictor-run|--seed|--generation-config)
      if (($# < 2)) || [[ -z "$2" || "$2" == --* || "$2" == -h ]]; then
        printf '%s requires a value.\n' "$1" >&2
        exit 2
      fi
      case "$1" in
        --experiment) EXPERIMENT_NAME="$2" ;;
        --predictor-run) PREDICTOR_RUN="$2" ;;
        --seed) MASTER_SEED="$2" ;;
        --generation-config) GENERATION_CONFIG="$2" ;;
      esac
      shift
      ;;
    --with-tests)
      RUN_TESTS=1
      ;;
    --dry-run)
      DRY_RUN=1
      ;;
    --resume)
      RESUME=1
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

if [[ -n "${PREDICTOR_RUN}" ]] && [[ "${PREDICTOR_RUN}" != /* ]]; then
  PREDICTOR_RUN="${PROJECT_DIR}/${PREDICTOR_RUN}"
fi

if [[ "${GENERATION_CONFIG}" != /* ]]; then
  GENERATION_CONFIG="${PROJECT_DIR}/${GENERATION_CONFIG}"
fi

if [[ -z "${EXPERIMENT_NAME}" ]]; then
  if ((RESUME == 1)); then
    printf '%s\n' '--resume requires --experiment experiment_NN.' >&2
    exit 2
  fi
  EXPERIMENT_NAME="$(next_experiment_name)"
elif [[ ! "${EXPERIMENT_NAME}" =~ ^experiment_[0-9]+$ ]]; then
  printf 'Invalid experiment name: %s. Expected experiment_NN.\n' "${EXPERIMENT_NAME}" >&2
  exit 2
fi

OUTPUT_ROOT="${OUTPUTS_DIR}/${EXPERIMENT_NAME}"
export AMP_OUTPUT_ROOT="${OUTPUT_ROOT}"
REPRO_DIR="${OUTPUT_ROOT}/intermediate/reproducibility"
CONFIG_SNAPSHOT_DIR="${REPRO_DIR}/input_configs"
CHECKSUMS_PATH="${REPRO_DIR}/input_checksums.sha256"
cd "${PROJECT_DIR}"

if [[ "${CONDA_DEFAULT_ENV:-}" != "iter" ]]; then
  printf 'Activate the iter environment first: conda activate iter\n' >&2
  exit 1
fi
for executable in python conda; do
  if ! command -v "${executable}" >/dev/null 2>&1; then
    printf 'Required command is missing: %s\n' "${executable}" >&2
    exit 1
  fi
done

# TensorFlow must find the CUDA libraries installed in the active environment.
export LD_LIBRARY_PATH="$(python - <<'PY_CUDA'
import os
import sysconfig
from pathlib import Path
paths = [str(path) for path in sorted((Path(sysconfig.get_path("purelib")) / "nvidia").glob("*/lib"))]
paths.extend(path for path in os.environ.get("LD_LIBRARY_PATH", "").split(":") if path)
print(":".join(dict.fromkeys(paths)))
PY_CUDA
)"

if [[ -n "${MASTER_SEED}" ]]; then
  seed_values="$(python - "${MASTER_SEED}" <<'PY_SEED'
import sys
from stch_amp.config_io import derive_generator_seeds
try:
    master = int(sys.argv[1])
    seeds = derive_generator_seeds(master)
except ValueError as error:
    raise SystemExit(f"Invalid --seed: {error}")
print(master, seeds["final_sampling"])
PY_SEED
)"
  read -r MASTER_SEED FINAL_SEED <<< "${seed_values}"
  export PYTHONHASHSEED="${MASTER_SEED}"
fi

prepare_predictors() {
  python - "${PREDICTOR_RUN}" "${OUTPUT_ROOT}" "${GENERATION_CONFIG}" "${MASTER_SEED}" "${VAE_CONFIG}" "${ACTIVITY_CONFIG}" "${PROPERTY_CONFIG}" "$1" <<'PY'
import sys
from stch_amp.config_io import load_config, prepare_predictor_run, validate_feedback_config
config, _ = load_config(sys.argv[3])
validate_feedback_config(config.get("generation", {}), config.get("vae_update", {}))
result = prepare_predictor_run(sys.argv[1] or None, *sys.argv[2:4],
    write=sys.argv[8] == "write",
    master_seed=int(sys.argv[4]) if sys.argv[4] else None,
    vae_config=sys.argv[5], activity_config=sys.argv[6], property_config=sys.argv[7])
if sys.argv[8] == "check":
    print("Predictors:", result["predictor_run"] if result["predictors_reused"] else "train new MIC/HC50 models")
    if result["relocated_paths"]:
        print("Resolved predictor paths:", result["relocated_paths"])
PY
}

export PYTHONHASHSEED="${PYTHONHASHSEED:-668}"
export TF_DETERMINISTIC_OPS="${TF_DETERMINISTIC_OPS:-1}"
export TF_CUDNN_DETERMINISTIC="${TF_CUDNN_DETERMINISTIC:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

run_command() {
  printf 'Running:'
  printf ' %q' "$@"
  printf '\n'
  if ((DRY_RUN == 0)); then
    "$@"
  fi
}

require_files() {
  local path
  for path in "$@"; do
    if [[ ! -f "${path}" ]]; then
      printf 'Required training input is missing: %s\n' "${path}" >&2
      exit 1
    fi
  done
}

file_count() {
  local path count=0
  for path in "$@"; do
    if [[ -f "${path}" ]]; then
      count=$((count + 1))
    fi
  done
  printf '%d' "${count}"
}

prepare_property_data() {
  local count
  count="$(file_count "${PROPERTY_FILES[@]}")"
  if ((count != 0 && count != ${#PROPERTY_FILES[@]})); then
    printf 'Property-data preparation is incomplete; restore the missing files.\n' >&2
    exit 1
  fi
  run_command python -m stch_amp.prepare_property_data download \
    --config "${PROPERTY_DATA_CONFIG}"
  if ((count == ${#PROPERTY_FILES[@]})); then
    return
  fi
  run_command python -m stch_amp.prepare_property_data build \
    --config "${PROPERTY_DATA_CONFIG}"
}

if ((RESUME == 1)); then
  if [[ -n "${PREDICTOR_RUN}" ]]; then
    printf '%s\n' '--resume cannot be combined with --predictor-run.' >&2
    exit 2
  fi
  if [[ "${GENERATION_CONFIG}" != "${SCRIPT_DIR}/configs/iterative_generation.json" ]]; then
    printf '%s\n' '--resume uses the saved experiment config; omit --generation-config.' >&2
    exit 2
  fi
  if [[ -f "${REPRO_DIR}/generator_seeds.json" ]]; then
    saved_seeds="$(python - "${REPRO_DIR}/generator_seeds.json" "${MASTER_SEED}" <<'PY_RESUME'
import json
import sys
with open(sys.argv[1], encoding='utf-8') as handle:
    saved = json.load(handle)
if sys.argv[2] and int(sys.argv[2]) != saved['master_seed']:
    raise SystemExit('Resume --seed differs from the saved master seed.')
print(saved['master_seed'], saved['stage_seeds']['final_sampling'])
PY_RESUME
)"
    read -r MASTER_SEED FINAL_SEED <<< "${saved_seeds}"
    export PYTHONHASHSEED="${MASTER_SEED}"
  elif [[ -n "${MASTER_SEED}" ]]; then
    printf '%s\n' 'This experiment has no saved master seed; resume without --seed.' >&2
    exit 2
  fi
  GENERATION_CONFIG="${CONFIG_SNAPSHOT_DIR}/iterative_generation.json"
  ACTIVITY_CONFIG="${CONFIG_SNAPSHOT_DIR}/measured_activity.json"
  require_files "${GENERATION_CONFIG}" "${ACTIVITY_CONFIG}"
  if [[ -f "${OUTPUT_ROOT}/generation/run_summary.json" ]]; then
    python - "${OUTPUT_ROOT}/generation/run_summary.json" <<'PY_COMPLETE'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as handle:
    summary = json.load(handle)
if not summary.get("stop_reason") or summary.get("cycles_completed") != len(summary.get("cycles", [])):
    raise SystemExit("Iteration summary is incomplete; restore its completed record before final sampling.")
print("Iteration is complete; continuing final sampling.")
PY_COMPLETE
  else
    python -m stch_amp.gen_iter --config "${GENERATION_CONFIG}" --resume-check
  fi
  if ((RUN_TESTS == 1)); then
    run_command "${SCRIPT_DIR}/validation/run_tests.sh"
  fi
  if [[ ! -f "${OUTPUT_ROOT}/generation/run_summary.json" ]]; then
    run_command python -m stch_amp.gen_iter --config "${GENERATION_CONFIG}" --resume
  fi
  run_command python -m stch_amp.gen_iter --activity-from "${OUTPUT_ROOT}" \
    --final-seed "${FINAL_SEED}" --activity-config "${ACTIVITY_CONFIG}"
  if ((DRY_RUN == 1)); then
    printf 'Resume dry run completed.\n'
  else
    printf 'Resumed run completed: %s\n' "${OUTPUT_ROOT}"
  fi
  exit 0
fi

require_files \
  "${VAE_CONFIG}" \
  "${PROPERTY_DATA_CONFIG}" \
  "${PROPERTY_CONFIG}" \
  "${GENERATION_CONFIG}" \
  "${ACTIVITY_CONFIG}" \
  "${RAW_UNIREF}" \
  "${ESAMPMIC_INPUTS[@]}" \
  "${PROJECT_DIR}/data/property_predictor/hemopi2/cross_val_dataset.csv" \
  "${PROJECT_DIR}/data/property_predictor/hemopi2/independent_dataset.csv"
prepare_predictors check

printf 'Experiment output: %s\n' "${OUTPUT_ROOT}"
printf 'CUDA visible devices: %s\n' "${CUDA_VISIBLE_DEVICES}"

require_fresh_output() {
  if ((DRY_RUN == 0)) && [[ -d "${OUTPUT_ROOT}" ]] && \
     [[ -n "$(find "${OUTPUT_ROOT}" -mindepth 1 -print -quit)" ]]; then
    printf 'Fresh output directory required; it is already non-empty: %s\n' \
      "${OUTPUT_ROOT}" >&2
    exit 1
  fi
}
require_fresh_output

if ((RUN_TESTS == 1)); then
  run_command "${SCRIPT_DIR}/validation/run_tests.sh"
fi

prepare_property_data

if ((DRY_RUN == 0)); then
  require_files "${PROPERTY_FILES[@]}"
  require_fresh_output
  mkdir -p "${CONFIG_SNAPSHOT_DIR}"
  printf '%s\n' "${EXPERIMENT_NAME}" > "${REPRO_DIR}/experiment_name.txt"
  printf '%s\n' "${OUTPUT_ROOT}" > "${REPRO_DIR}/output_root.txt"
  printf '%s\n' "${CUDA_VISIBLE_DEVICES}" > "${REPRO_DIR}/cuda_visible_devices.txt"
  conda list --json > "${REPRO_DIR}/conda_packages.json"
  checksum_inputs=(
    "${VAE_CONFIG}"
    "${PROPERTY_DATA_CONFIG}"
    "${PROPERTY_CONFIG}"
    "${GENERATION_CONFIG}"
    "${ACTIVITY_CONFIG}"
    stch_amp/train.py
    stch_amp/train_properties.py
    stch_amp/prepare_property_data.py
    stch_amp/gen_iter.py
    stch_amp/generation/pipeline.py
    stch_amp/config_io.py
    stch_amp/predictors/prott5.py
    stch_amp/predictors/property_model.py
    stch_amp/generation/candidate_evaluator.py
    "${RAW_UNIREF}"
    "${PROPERTY_FILES[@]}"
    "${DBAASP_PATH}"
    "${ESAMPMIC_INPUTS[@]}"
  )
  sha256sum "${checksum_inputs[@]}" > "${CHECKSUMS_PATH}"
  cp "${PROPERTY_DATA_CONFIG}" "${CONFIG_SNAPSHOT_DIR}/property_data.json"
  if [[ -n "${PREDICTOR_RUN}" ]]; then
    cp "${PREDICTOR_RUN}/training_summary.json" "${CONFIG_SNAPSHOT_DIR}/predictor_training_summary.json"
    sha256sum "${PREDICTOR_RUN}/training_summary.json" >> "${CHECKSUMS_PATH}"
  fi
fi

run_command prepare_predictors write
GENERATION_CONFIG="${CONFIG_SNAPSHOT_DIR}/iterative_generation.json"
VAE_CONFIG="${CONFIG_SNAPSHOT_DIR}/pretrain_vae.json"
ACTIVITY_CONFIG="${CONFIG_SNAPSHOT_DIR}/measured_activity.json"
PROPERTY_CONFIG="${CONFIG_SNAPSHOT_DIR}/property_model.json"
if ((DRY_RUN == 0)); then
  sha256sum "${VAE_CONFIG}" "${ACTIVITY_CONFIG}" "${PROPERTY_CONFIG}" >> "${CHECKSUMS_PATH}"
  if [[ -n "${MASTER_SEED}" ]]; then
    sha256sum "${REPRO_DIR}/generator_seeds.json" >> "${CHECKSUMS_PATH}"
  fi
fi

run_command python -m stch_amp.train \
  --config "${VAE_CONFIG}"

if [[ -z "${PREDICTOR_RUN}" ]]; then
  run_command python -m stch_amp.train_properties --config "${PROPERTY_CONFIG}"
fi
if ((DRY_RUN == 0)); then
  sha256sum "${GENERATION_CONFIG}" \
    "${OUTPUT_ROOT}/training/properties/training_summary.json" \
    "${OUTPUT_ROOT}/training/properties/mic_metadata.json" \
    "${OUTPUT_ROOT}/training/properties/hc50_metadata.json" \
    "${OUTPUT_ROOT}/training/properties/property_support.npz" >> "${CHECKSUMS_PATH}"
fi

run_command python -m stch_amp.gen_iter \
  --config "${GENERATION_CONFIG}"

run_command python -m stch_amp.gen_iter \
  --activity-from "${OUTPUT_ROOT}" --final-seed "${FINAL_SEED}" --activity-config "${ACTIVITY_CONFIG}"

if ((DRY_RUN == 1)); then
  printf 'Dry run completed.\n'
else
  printf 'Run completed: %s\n' "${OUTPUT_ROOT}"
fi
