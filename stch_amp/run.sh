#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPOSITORY_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
OUTPUTS_DIR="${REPOSITORY_DIR}/outputs"
VAE_CONFIG="${SCRIPT_DIR}/configs/pretrain_vae.json"
PROPERTY_DATA_CONFIG="${SCRIPT_DIR}/configs/property_data.json"
PROPERTY_CONFIG="${SCRIPT_DIR}/configs/property_model.json"
GENERATION_CONFIG="${SCRIPT_DIR}/configs/iterative_generation.json"
ACTIVITY_CONFIG="${SCRIPT_DIR}/configs/measured_activity.json"
RAW_UNIREF="${PROJECT_DIR}/data/pretraining/uniref-cropped.csv"
QMAP_DIR="${PROJECT_DIR}/data/property_predictor/qmap"
PROPERTY_MIC="${PROJECT_DIR}/data/property_predictor/labels/mic.csv"
PROPERTY_HC50="${PROJECT_DIR}/data/property_predictor/labels/hc50.csv"
PROPERTY_REPORT="${PROJECT_DIR}/data/property_predictor/reports/property_data.json"
PROPERTY_CONFLICTS="${PROJECT_DIR}/data/property_predictor/reports/label_conflicts.csv"
ESAMPMIC_DIR="${PROJECT_DIR}/data/property_predictor/esampmic"
ESAMPMIC_MIC="${PROJECT_DIR}/data/property_predictor/labels_esampmic/mic.csv"
ESAMPMIC_SPLIT="${PROJECT_DIR}/data/property_predictor/splits_esampmic/mic_official_split.csv"
ESAMPMIC_REPORT="${PROJECT_DIR}/data/property_predictor/reports_esampmic/mic_data.json"

RUN_TESTS=0
DRY_RUN=0
EXPERIMENT_NAME=""
GENERATION_CONFIG_OVERRIDE=""
PREDICTOR_RUN=""
MASTER_SEED=""
FINAL_SEED=194297

usage() {
  printf '%s\n' \
    "Usage: $0 [--experiment NAME] [--predictor-run PATH] [--seed INTEGER] [--generation-config PATH] [--with-tests] [--dry-run]" \
    "" \
    "Retrains the initial VAE from UniRef and trains ProtT5-LoRA MIC and HC50" \
    "predictors. With --predictor-run, reuses predictors instead. Then" \
    "runs iterative Tchebycheff-guided generation, measured-activity fine-tuning," \
    "and frozen 10000-output external evaluation. Without --experiment, the" \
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
    --seed)
      if (($# < 2)) || [[ -z "$2" ]]; then
        printf '%s\n' '--seed requires a nonnegative integer master seed.' >&2
        exit 2
      fi
      MASTER_SEED="$2"
      shift
      ;;
    --generation-config)
      if (($# < 2)); then
        printf '%s\n' '--generation-config requires a JSON config path.' >&2
        exit 2
      fi
      GENERATION_CONFIG_OVERRIDE="$2"
      shift
      ;;
    --predictor-run)
      if (($# < 2)); then
        printf '%s\n' '--predictor-run requires a completed ProtT5 predictor directory.' >&2
        exit 2
      fi
      PREDICTOR_RUN="$2"
      shift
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

if [[ -n "${GENERATION_CONFIG_OVERRIDE}" ]]; then
  if [[ "${GENERATION_CONFIG_OVERRIDE}" = /* ]]; then
    GENERATION_CONFIG="${GENERATION_CONFIG_OVERRIDE}"
  else
    GENERATION_CONFIG="${PROJECT_DIR}/${GENERATION_CONFIG_OVERRIDE}"
  fi
fi

if [[ -z "${EXPERIMENT_NAME}" ]]; then
  EXPERIMENT_NAME="$(next_experiment_name)"
elif [[ ! "${EXPERIMENT_NAME}" =~ ^experiment_[0-9]+$ ]]; then
  printf 'Invalid experiment name: %s\n' "${EXPERIMENT_NAME}" >&2
  printf '%s\n' 'Use the form experiment_NN, for example experiment_05.' >&2
  exit 2
fi

OUTPUT_ROOT="${OUTPUTS_DIR}/${EXPERIMENT_NAME}"
export AMP_OUTPUT_ROOT="${OUTPUT_ROOT}"
cd "${REPOSITORY_DIR}"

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

python - "${PREDICTOR_RUN}" "${OUTPUT_ROOT}" "${GENERATION_CONFIG}" "${MASTER_SEED}" "${VAE_CONFIG}" "${ACTIVITY_CONFIG}" "${PROPERTY_CONFIG}" <<'PY_PREFLIGHT'
import sys
from stch_amp.config_io import prepare_predictor_run
result = prepare_predictor_run(sys.argv[1] or None, *sys.argv[2:4],
    master_seed=int(sys.argv[4]) if sys.argv[4] else None,
    vae_config=sys.argv[5], activity_config=sys.argv[6], property_config=sys.argv[7])
if result["predictors_reused"]:
    print("Reusing completed ProtT5-LoRA MIC and HC50 predictors:", result["predictor_run"])
else:
    print("Train new internal predictors: frozen ProtT5 MIC heads, MIC LoRA, and Transformer HC50.")
print("Initial VAE: train from UniRef; no source VAE weights reused.")
if result["stage_seeds"] is not None:
    print("Generator master seed:", result["master_seed"])
    print("Derived generator seeds:", result["stage_seeds"])
if result["relocated_paths"]:
    print("Resolved archived predictor paths:", result["relocated_paths"])
PY_PREFLIGHT

export PYTHONHASHSEED="${PYTHONHASHSEED:-20260716}"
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

prepare_short_data() {
  local path
  for path in "${RAW_UNIREF}"; do
    if [[ ! -f "${path}" ]]; then
      printf 'Required training input is missing: %s\n' "${path}" >&2
      exit 1
    fi
  done
  printf 'UniRef initial pretraining input verified; iterative feedback uses generated peptides.\n'
}

property_file_count() {
  local path
  local count=0
  for path in \
    "${PROPERTY_MIC}" \
    "${PROPERTY_HC50}" \
    "${PROPERTY_REPORT}" \
    "${PROPERTY_CONFLICTS}" \
    "${PROJECT_DIR}/data/property_predictor/splits/qmap_split_0.csv" \
    "${PROJECT_DIR}/data/property_predictor/splits/qmap_split_1.csv" \
    "${PROJECT_DIR}/data/property_predictor/splits/qmap_split_2.csv" \
    "${PROJECT_DIR}/data/property_predictor/splits/qmap_split_3.csv" \
    "${PROJECT_DIR}/data/property_predictor/splits/qmap_split_4.csv"; do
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
      "${PROJECT_DIR}/data/property_predictor/labels"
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
    run_command python -m stch_amp.prepare_property_data download \
      --config "${PROPERTY_DATA_CONFIG}"
  elif ((qmap_count != 6)); then
    printf '%s\n' \
      'QMAP download is incomplete; restore all six fixed-revision files.' >&2
    exit 1
  fi
  run_command python -m stch_amp.prepare_property_data build \
    --config "${PROPERTY_DATA_CONFIG}"
}

prepare_esampmic_data() {
  local path count=0
  for path in "${ESAMPMIC_MIC}" "${ESAMPMIC_SPLIT}" "${ESAMPMIC_REPORT}"; do
    if [[ -f "${path}" ]]; then
      count=$((count + 1))
    fi
  done
  if ((count == 3)); then
    printf 'Prepared esAMPMIC data: %s\n' "${ESAMPMIC_MIC}"
    return
  fi
  if ((count != 0)); then
    printf '%s\n' \
      'esAMPMIC preparation is incomplete; restore all three derived files.' >&2
    exit 1
  fi
  run_command python -m stch_amp.prepare_property_data build-esampmic \
    --config "${PROPERTY_DATA_CONFIG}"
}

for required in \
  "${VAE_CONFIG}" \
  "${PROPERTY_DATA_CONFIG}" \
  "${PROPERTY_CONFIG}" \
  "${GENERATION_CONFIG}" \
  "${ACTIVITY_CONFIG}" \
  "${ESAMPMIC_DIR}/data/EC_X_train_40.csv" \
  "${ESAMPMIC_DIR}/data/EC_X_val_40.csv" \
  "${ESAMPMIC_DIR}/data/EC_X_test_40.csv" \
  "${ESAMPMIC_DIR}/data/SA_X_train_40.csv" \
  "${ESAMPMIC_DIR}/data/SA_X_val_40.csv" \
  "${ESAMPMIC_DIR}/data/SA_X_test_40.csv" \
  "${ESAMPMIC_DIR}/data/PA_X_train_40.csv" \
  "${ESAMPMIC_DIR}/data/PA_X_val_40.csv" \
  "${ESAMPMIC_DIR}/data/PA_X_test_40.csv" \
  "${PROJECT_DIR}/data/property_predictor/hemopi2/cross_val_dataset.csv" \
  "${PROJECT_DIR}/data/property_predictor/hemopi2/independent_dataset.csv"; do
  if [[ ! -f "${required}" ]]; then
    printf 'Required input is missing: %s\n' "${required}" >&2
    exit 1
  fi
done

if python - "${GENERATION_CONFIG}" <<'PY'
import json
import sys
from pathlib import Path

config_path = Path(sys.argv[1])
with config_path.open(encoding="utf-8") as handle:
    config = json.load(handle)
expected = {
    "generation": {
        "target_selected": 2000,
        "historical_feedback_count": 1000,
        "high_performance_feedback_count": 1000,
        "species_resolved_high_performance": True,
        "feedback_composition_limits": True,
        "min_feasible_before_selection": 10000,
        "max_proposals": 50000,
    },
    "vae_update": {
        "fixed_feedback_count": 2000,
        "generated_feedback_only": True,
        "current_candidate_fraction": 0.5,
        "historical_candidate_fraction": 0.5,
        "min_training_size": 2000,
    },
}
print(f"Generation config: {config_path.resolve()}", flush=True)
errors = []
for section, fields in expected.items():
    for key, required in fields.items():
        actual = config.get(section, {}).get(key)
        print(f"  {section}.{key} = {actual!r}", flush=True)
        if actual != required or isinstance(actual, bool) != isinstance(required, bool):
            errors.append(f"{section}.{key}: expected {required!r}, got {actual!r}")
if errors:
    print("Feedback configuration check failed before training:", file=sys.stderr)
    for error in errors:
        print(f"  {error}", file=sys.stderr)
    raise SystemExit(1)
print(
    "High-performance rule: all three robust MIC values <= 10 uM "
    "AND robust HC50 >= 100 uM; "
    "uncertainty/OOD checks remain enabled.",
    flush=True,
)
print(
    "Feedback policy verified: 2000 unique generated training peptides; "
    "targets 1000 current high performers + 1000 historical high performers. "
    "At 50000 proposals, fill current gaps from current ranking, historical gaps from historical ranking, "
    "then remaining history shortage from current ranking. UniRef iterative training count: 0.",
    flush=True,
)

PY
then
  :
else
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
prepare_esampmic_data

if ((DRY_RUN == 0)); then
  prepare_short_data
  if [[ "$(property_file_count)" != "9" ]]; then
    printf '%s\n' 'Property-data preparation did not produce all outputs.' >&2
    exit 1
  fi
  prepare_esampmic_data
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
    stch_amp/configs/pretrain_vae.json
    stch_amp/configs/property_data.json
    stch_amp/configs/property_model.json
    "${GENERATION_CONFIG}"
    "${ACTIVITY_CONFIG}"
    analysis/stch_eval.py
    stch_amp/train.py
    stch_amp/train_properties.py
    stch_amp/gen_iter.py
    stch_amp/generation/pipeline.py
    stch_amp/config_io.py
    stch_amp/predictors/prott5.py
    stch_amp/predictors/property_model.py
    stch_amp/generation/candidate_evaluator.py
    data/pretraining/uniref-cropped.csv
    data/property_predictor/labels_esampmic/mic.csv
    data/property_predictor/labels/hc50.csv
    data/property_predictor/splits_esampmic/mic_official_split.csv
    data/property_predictor/reports_esampmic/mic_data.json
    data/property_predictor/esampmic/data/EC_X_train_40.csv
    data/property_predictor/esampmic/data/EC_X_val_40.csv
    data/property_predictor/esampmic/data/EC_X_test_40.csv
    data/property_predictor/esampmic/data/SA_X_train_40.csv
    data/property_predictor/esampmic/data/SA_X_val_40.csv
    data/property_predictor/esampmic/data/SA_X_test_40.csv
    data/property_predictor/esampmic/data/PA_X_train_40.csv
    data/property_predictor/esampmic/data/PA_X_val_40.csv
    data/property_predictor/esampmic/data/PA_X_test_40.csv
    data/property_predictor/labels/mic.csv
    data/property_predictor/splits/qmap_split_0.csv
  )
  sha256sum "${checksum_inputs[@]}" > \
    "${OUTPUT_ROOT}/intermediate/reproducibility/input_checksums.sha256"
  config_snapshot_dir="${OUTPUT_ROOT}/intermediate/reproducibility/input_configs"
  mkdir -p "${config_snapshot_dir}"
  cp "${PROPERTY_DATA_CONFIG}" "${config_snapshot_dir}/property_data.json"
  if [[ -n "${PREDICTOR_RUN}" ]]; then
    cp "${PREDICTOR_RUN}/training_summary.json" "${config_snapshot_dir}/predictor_training_summary.json"
    sha256sum "${PREDICTOR_RUN}/training_summary.json" \
      stch_amp/predictors/prott5.py >> "${OUTPUT_ROOT}/intermediate/reproducibility/input_checksums.sha256"
  fi
  cd "${REPOSITORY_DIR}"
fi

run_command python - "${PREDICTOR_RUN}" "${OUTPUT_ROOT}" "${GENERATION_CONFIG}" "${MASTER_SEED}" "${VAE_CONFIG}" "${ACTIVITY_CONFIG}" "${PROPERTY_CONFIG}" <<'PY_SETUP'
import sys
from stch_amp.config_io import prepare_predictor_run
print(prepare_predictor_run(sys.argv[1] or None, *sys.argv[2:4], write=True,
    master_seed=int(sys.argv[4]) if sys.argv[4] else None,
    vae_config=sys.argv[5], activity_config=sys.argv[6], property_config=sys.argv[7]))
PY_SETUP
GENERATION_CONFIG="${OUTPUT_ROOT}/intermediate/reproducibility/input_configs/iterative_generation.json"
VAE_CONFIG="${OUTPUT_ROOT}/intermediate/reproducibility/input_configs/pretrain_vae.json"
ACTIVITY_CONFIG="${OUTPUT_ROOT}/intermediate/reproducibility/input_configs/measured_activity.json"
PROPERTY_CONFIG="${OUTPUT_ROOT}/intermediate/reproducibility/input_configs/property_model.json"
if ((DRY_RUN == 0)); then
  sha256sum "${VAE_CONFIG}" "${ACTIVITY_CONFIG}" "${PROPERTY_CONFIG}" >> "${OUTPUT_ROOT}/intermediate/reproducibility/input_checksums.sha256"
  if [[ -n "${MASTER_SEED}" ]]; then
    sha256sum "${OUTPUT_ROOT}/intermediate/reproducibility/generator_seeds.json" >> "${OUTPUT_ROOT}/intermediate/reproducibility/input_checksums.sha256"
  fi
fi

run_command python -m analysis.stch_eval \
  --stage check --experiment-dir "${OUTPUT_ROOT}" --activity-config "${ACTIVITY_CONFIG}"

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
    "${OUTPUT_ROOT}/training/properties/property_support.npz" >> "${OUTPUT_ROOT}/intermediate/reproducibility/input_checksums.sha256"
fi

run_command python -m stch_amp.gen_iter \
  --config "${GENERATION_CONFIG}"

run_command python -m stch_amp.train \
  --measured-activity-from "${OUTPUT_ROOT}" --stage all --final-seed "${FINAL_SEED}" --activity-config "${ACTIVITY_CONFIG}"

run_command python -m stch_amp.gen_iter \
  --activity-from "${OUTPUT_ROOT}" --final-seed "${FINAL_SEED}" --activity-config "${ACTIVITY_CONFIG}"

run_command python -m analysis.stch_eval \
  --experiment-dir "${OUTPUT_ROOT}" --stage all --activity-config "${ACTIVITY_CONFIG}"

if ((DRY_RUN == 1)); then
  printf 'Dry run completed; no training command was executed.\n'
else
  printf 'ProtT5-LoRA STCH-AMP run completed: %s\n' "${OUTPUT_ROOT}"
  printf 'Performance acceptance: %s\n' "${OUTPUT_ROOT}/analysis/measured_activity/acceptance.json"
fi
