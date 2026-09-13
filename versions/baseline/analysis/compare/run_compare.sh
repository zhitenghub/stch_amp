#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
REPOSITORY_ROOT="$(cd -- "${PROJECT_ROOT}/.." && pwd)"
BASE_CONFIG="${SCRIPT_DIR}/config.json"

MODE=""
EXPERIMENT=""
RUN_ID=""
SOURCE_RUN_ID=""
SEED_OFFSET=0
DRY_RUN=false

usage() {
    cat <<'EOF'
Run the complete AMP pipeline comparison from one safe entry point.

Usage:
  run_compare.sh --mode rescore --experiment NAME --run-id ID \
      --source-run-id FULL_RUN_ID [--dry-run]
  run_compare.sh --mode full --experiment NAME --run-id ID \
      [--seed-offset INTEGER] [--dry-run]

Modes:
  rescore  Reuse the existing third-party native final sequences. Import the
           selected experiment's final sequences, regenerate Random, apply the
           selected experiment's frozen MIC/HC50 evaluators, and remake tables
           and figures.

  full     Regenerate LSTM, PepGAN, HydrAMP, PepCVAE, BasicCVAE,
           SoftPrompt-MCLAMP, HMAMP, and Random in a new run directory before
           applying the common evaluator.

Options:
  --experiment NAME      Completed output directory below outputs/, for example
                         experiment_09.
  --run-id ID            Unique directory name below compare/runs/. Existing
                         run directories are never overwritten.
  --source-run-id ID     Completed full run whose third-party cohorts are
                         reused in rescore mode. Required only for rescore.
  --seed-offset INTEGER  Non-negative offset added to baseline seeds in full
                         mode. Default: 0. Not accepted in rescore mode.
  --dry-run              Validate inputs and print the planned commands without
                         creating files or running models.
  -h, --help             Show this help message.

Examples:
  bash compare/run_compare.sh \
      --mode rescore --experiment experiment_09 --run-id exp09_rescore \
      --source-run-id exp09_full_repeat00

  bash compare/run_compare.sh \
      --mode full --experiment experiment_09 --run-id exp09_repeat01 \
      --seed-offset 1
EOF
}

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

require_command() {
    command -v "$1" >/dev/null 2>&1 || fail "Required command not found: $1"
}

resolve_project_path() {
    local configured_path="$1"
    if [[ "${configured_path}" = /* ]]; then
        realpath -m -- "${configured_path}"
    else
        realpath -m -- "${PROJECT_ROOT}/${configured_path}"
    fi
}

require_file() {
    [[ -s "$1" ]] || fail "Required non-empty file is missing: $1"
}

require_directory() {
    [[ -d "$1" ]] || fail "Required directory is missing: $1"
}

require_git_revision() {
    local source_root="$1"
    local expected_revision="$2"
    local actual_revision

    actual_revision="$(git -C "${source_root}" rev-parse HEAD)"
    [[ "${actual_revision}" == "${expected_revision}" ]] \
        || fail "Git revision mismatch for ${source_root}: expected ${expected_revision}, found ${actual_revision}."
    [[ -z "$(git -C "${source_root}" status --porcelain)" ]] \
        || fail "Pinned source contains uncommitted changes: ${source_root}"
}

require_conda_environment() {
    local environment_name="$1"
    local environments_json="$2"
    jq -e --arg name "${environment_name}" \
        'any(.envs[]; (split("/") | last) == $name)' \
        <<<"${environments_json}" >/dev/null \
        || fail "Required Conda environment is missing: ${environment_name}"
}

print_command() {
    printf 'DRY-RUN:'
    printf ' %q' "$@"
    printf '\n'
}

run_command() {
    if [[ "${DRY_RUN}" == true ]]; then
        print_command "$@"
    else
        "$@"
    fi
}

run_from_project_root() {
    if [[ "${DRY_RUN}" == true ]]; then
        printf 'DRY-RUN: (cd %q &&' "${PROJECT_ROOT}"
        printf ' %q' "$@"
        printf ')\n'
    else
        (
            cd -- "${PROJECT_ROOT}"
            "$@"
        )
    fi
}

parse_arguments() {
    while (($#)); do
        case "$1" in
            --mode)
                (($# >= 2)) || fail "--mode requires a value."
                MODE="$2"
                shift 2
                ;;
            --experiment)
                (($# >= 2)) || fail "--experiment requires a value."
                EXPERIMENT="$2"
                shift 2
                ;;
            --run-id)
                (($# >= 2)) || fail "--run-id requires a value."
                RUN_ID="$2"
                shift 2
                ;;
            --source-run-id)
                (($# >= 2)) || fail "--source-run-id requires a value."
                SOURCE_RUN_ID="$2"
                shift 2
                ;;
            --seed-offset)
                (($# >= 2)) || fail "--seed-offset requires a value."
                SEED_OFFSET="$2"
                shift 2
                ;;
            --dry-run)
                DRY_RUN=true
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                fail "Unknown argument: $1"
                ;;
        esac
    done
}

validate_arguments() {
    [[ "${MODE}" == "rescore" || "${MODE}" == "full" ]] \
        || fail "--mode must be either rescore or full."
    [[ -n "${EXPERIMENT}" ]] || fail "--experiment is required."
    [[ -n "${RUN_ID}" ]] || fail "--run-id is required."
    [[ "${EXPERIMENT}" =~ ^[A-Za-z0-9._-]+$ ]] \
        || fail "--experiment contains unsupported characters."
    [[ "${RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]] \
        || fail "--run-id contains unsupported characters."
    [[ "${SEED_OFFSET}" =~ ^[0-9]+$ ]] \
        || fail "--seed-offset must be a non-negative integer."
    if [[ "${MODE}" == "rescore" && "${SEED_OFFSET}" != "0" ]]; then
        fail "--seed-offset is only valid in full mode."
    fi
    if [[ "${MODE}" == "rescore" ]]; then
        [[ "${SOURCE_RUN_ID}" =~ ^[A-Za-z0-9._-]+$ ]] \
            || fail "--source-run-id is required in rescore mode."
        [[ "${SOURCE_RUN_ID}" != "${RUN_ID}" ]] \
            || fail "--source-run-id and --run-id must be different."
    elif [[ -n "${SOURCE_RUN_ID}" ]]; then
        fail "--source-run-id is only valid in rescore mode."
    fi
}

validate_completed_experiment() {
    local experiment_root="$1"
    local run_summary="${experiment_root}/generation/run_summary.json"

    require_file "${run_summary}"
    require_file "${experiment_root}/generation/final_candidates.csv"
    require_file "${experiment_root}/generation/final_candidates.fasta"
    require_file "${experiment_root}/generation/all_candidates_audited.csv"
    require_file "${experiment_root}/generation/all_candidates_audited_summary.json"
    require_file "${experiment_root}/intermediate/resolved_config.json"
    jq -e '
        (.cycles_completed | type == "number" and . > 0)
        and (.final_candidate_count | type == "number" and . > 0)
        and (.stop_reason | type == "string" and length > 0)
    ' "${run_summary}" >/dev/null \
        || fail "Experiment run summary does not describe a completed run: ${run_summary}"
}

validate_rescore_inputs() {
    local source_run_root="$1"
    local required_count
    local candidate_count
    local configured_path
    local resolved_path
    local required_methods
    local sequence_count

    require_file "${source_run_root}/config.json"
    require_file "${source_run_root}/run_status.json"
    jq -e '.status == "completed" and .mode == "full"' \
        "${source_run_root}/run_status.json" >/dev/null \
        || fail "Rescore source must be a completed full run: ${source_run_root}"
    candidate_count="$(
        jq -r '.comparison_candidate_count' "${source_run_root}/config.json"
    )"
    required_count="$(jq -r '.comparison_candidate_count' "${BASE_CONFIG}")"
    [[ "${candidate_count}" -eq "${required_count}" ]] \
        || fail "Source run cohort size ${candidate_count} does not match required size ${required_count}."
    required_methods="$(jq -c '.methods | map(.method) | sort' "${BASE_CONFIG}")"
    jq -e --argjson required "${required_methods}" \
        '(.methods | map(.method) | sort) == $required' \
        "${source_run_root}/config.json" >/dev/null \
        || fail "Rescore source does not contain the complete configured method set."
    while IFS= read -r configured_path; do
        resolved_path="$(resolve_project_path "${configured_path}")"
        require_file "${resolved_path}"
        sequence_count="$(awk 'END {print NR - 1}' "${resolved_path}")"
        [[ "${sequence_count}" -eq "${candidate_count}" ]] \
            || fail "Rescore input must contain ${candidate_count} sequences: ${resolved_path}"
    done < <(
        jq -r '
            .methods[]
            | select(.method != "OurMethod" and .method != "Random")
            | .final_sequences_csv
        ' "${source_run_root}/config.json"
    )
}

validate_full_inputs() {
    local configured_path
    local source_root
    local expected_revision

    require_directory "$(resolve_project_path "$(jq -r '.phase2.source_root' "${BASE_CONFIG}")")"
    while IFS= read -r configured_path; do
        require_directory "$(resolve_project_path "${configured_path}")"
    done < <(jq -r '.phase2.models[].model_dir' "${BASE_CONFIG}")
    while IFS= read -r configured_path; do
        require_file "$(resolve_project_path "${configured_path}")"
    done < <(jq -r '.phase2.models[].pca_path' "${BASE_CONFIG}")

    configured_path="$(jq -r '.phase3.softprompt_mclamp.base_model_dir' "${BASE_CONFIG}")"
    require_file "$(resolve_project_path "${configured_path}")/pytorch_model.bin"
    configured_path="$(jq -r '.phase3.softprompt_mclamp.adapter_dir' "${BASE_CONFIG}")"
    require_file "$(resolve_project_path "${configured_path}")/adapter_model.safetensors"
    configured_path="$(jq -r '.phase3.softprompt_mclamp.esm_model_dir' "${BASE_CONFIG}")"
    require_file "$(resolve_project_path "${configured_path}")/model.safetensors"
    configured_path="$(jq -r '.phase3.softprompt_mclamp.classifier_path' "${BASE_CONFIG}")"
    require_file "$(resolve_project_path "${configured_path}")"
    configured_path="$(jq -r '.phase3.hmamp.archive' "${BASE_CONFIG}")"
    require_file "$(resolve_project_path "${configured_path}")"

    source_root="$(resolve_project_path "$(jq -r '.phase4.lstm.source_root' "${BASE_CONFIG}")")"
    require_directory "${source_root}"
    expected_revision="$(jq -r '.phase4.lstm.expected_revision' "${BASE_CONFIG}")"
    require_git_revision "${source_root}" "${expected_revision}"
    configured_path="$(jq -r '.phase4.lstm.training_csv' "${BASE_CONFIG}")"
    require_file "$(resolve_project_path "${configured_path}")"

    source_root="$(resolve_project_path "$(jq -r '.phase4.pepgan.source_root' "${BASE_CONFIG}")")"
    require_directory "${source_root}"
    expected_revision="$(jq -r '.phase4.pepgan.expected_revision' "${BASE_CONFIG}")"
    require_git_revision "${source_root}" "${expected_revision}"
    require_file "${source_root}/data/amp.txt"
    require_file "${source_root}/AMP_predictor/AMPcls-GRU256-64.json"
    require_file "${source_root}/AMP_predictor/AMPcls-GRU256-64.h5"
    configured_path="$(jq -r '.phase4.pepgan.patch_path' "${BASE_CONFIG}")"
    configured_path="$(resolve_project_path "${configured_path}")"
    require_file "${configured_path}"
    git -C "${source_root}" apply --check --unidiff-zero "${configured_path}" \
        || fail "PepGAN compatibility patch does not apply to ${source_root}."
}

build_rescore_config() {
    local run_relative="$1"
    local generated_at="$2"
    local source_relative="versions/baseline/analysis/compare/runs/${SOURCE_RUN_ID}"

    jq \
        --arg project_root "${PROJECT_ROOT}" \
        --arg experiment "${EXPERIMENT}" \
        --arg run_id "${RUN_ID}" \
        --arg run_relative "${run_relative}" \
        --arg source_relative "${source_relative}" \
        --arg source_run_id "${SOURCE_RUN_ID}" \
        --arg generated_at "${generated_at}" \
        '
        .project_root = $project_root
        | .phase1.our_method.source_csv =
            ("versions/baseline/outputs/" + $experiment + "/generation/final_candidates.csv")
        | .phase1.our_method.output_dir =
            ($run_relative + "/native_outputs/our_method")
        | .phase1.random_peptide.output_dir =
            ($run_relative + "/native_outputs/random_peptide")
        | .evaluation.experiment_root = ("versions/baseline/outputs/" + $experiment)
        | .evaluation.resolved_config =
            ("versions/baseline/outputs/" + $experiment + "/intermediate/resolved_config.json")
        | .methods |= map(
            if .method == "OurMethod" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/our_method/final_sequences.csv")
            elif .method == "Random" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/random_peptide/final_sequences.csv")
            elif .method == "LSTM" then
                .final_sequences_csv =
                    ($source_relative + "/native_outputs/lstm/final_sequences.csv")
            elif .method == "PepGAN" then
                .final_sequences_csv =
                    ($source_relative + "/native_outputs/pepgan/final_sequences.csv")
            elif .method == "HydrAMP" then
                .final_sequences_csv =
                    ($source_relative + "/native_outputs/hydramp/final_sequences.csv")
            elif .method == "PepCVAE" then
                .final_sequences_csv =
                    ($source_relative + "/native_outputs/pepcvae/final_sequences.csv")
            elif .method == "BasicCVAE" then
                .final_sequences_csv =
                    ($source_relative + "/native_outputs/basic_cvae/final_sequences.csv")
            elif .method == "SoftPrompt-MCLAMP" then
                .final_sequences_csv =
                    ($source_relative + "/native_outputs/softprompt_mclamp/final_sequences.csv")
            elif .method == "HMAMP" then
                .final_sequences_csv =
                    ($source_relative + "/native_outputs/hmamp/final_sequences.csv")
            else . end
        )
        | .results_dir = ($run_relative + "/results")
        | .comparison_run = {
            run_id: $run_id,
            mode: "rescore",
            experiment: $experiment,
            seed_offset: 0,
            reused_third_party_outputs: true,
            source_run_id: $source_run_id,
            generated_at: $generated_at
        }
        ' "${BASE_CONFIG}"
}

build_full_config() {
    local run_relative="$1"
    local generated_at="$2"

    jq \
        --arg project_root "${PROJECT_ROOT}" \
        --arg experiment "${EXPERIMENT}" \
        --arg run_id "${RUN_ID}" \
        --arg run_relative "${run_relative}" \
        --arg generated_at "${generated_at}" \
        --argjson seed_offset "${SEED_OFFSET}" \
        '
        .project_root = $project_root
        | .phase1.our_method.source_csv =
            ("versions/baseline/outputs/" + $experiment + "/generation/final_candidates.csv")
        | .phase1.our_method.output_dir =
            ($run_relative + "/native_outputs/our_method")
        | .phase1.random_peptide.output_dir =
            ($run_relative + "/native_outputs/random_peptide")
        | .phase1.random_peptide.seed += $seed_offset
        | .phase2.models |= map(
            if .model == "HydrAMP" then
                .output_dir = ($run_relative + "/native_outputs/hydramp")
            elif .model == "PepCVAE" then
                .output_dir = ($run_relative + "/native_outputs/pepcvae")
            elif .model == "Basic" then
                .output_dir = ($run_relative + "/native_outputs/basic_cvae")
            else . end
            | .seed += $seed_offset
        )
        | .phase3.softprompt_mclamp.output_dir =
            ($run_relative + "/native_outputs/softprompt_mclamp")
        | .phase3.softprompt_mclamp.seed += $seed_offset
        | .phase3.hmamp.data_dir =
            ($run_relative + "/native_outputs/hmamp/work/data")
        | .phase3.hmamp.checkpoint_dir =
            ($run_relative + "/native_outputs/hmamp/work/checkpoints")
        | .phase3.hmamp.output_dir =
            ($run_relative + "/native_outputs/hmamp")
        | .phase3.hmamp.training.seed += $seed_offset
        | .phase3.hmamp.generation.seed += $seed_offset
        | .phase4.lstm.output_dir =
            ($run_relative + "/native_outputs/lstm")
        | .phase4.lstm.seed += $seed_offset
        | .phase4.pepgan.output_dir =
            ($run_relative + "/native_outputs/pepgan")
        | .phase4.pepgan.seed += $seed_offset
        | .evaluation.experiment_root = ("versions/baseline/outputs/" + $experiment)
        | .evaluation.resolved_config =
            ("versions/baseline/outputs/" + $experiment + "/intermediate/resolved_config.json")
        | .evaluation.equal_size_hypervolume_seed += $seed_offset
        | .methods |= map(
            if .method == "OurMethod" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/our_method/final_sequences.csv")
            elif .method == "Random" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/random_peptide/final_sequences.csv")
            elif .method == "LSTM" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/lstm/final_sequences.csv")
            elif .method == "PepGAN" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/pepgan/final_sequences.csv")
            elif .method == "HydrAMP" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/hydramp/final_sequences.csv")
            elif .method == "PepCVAE" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/pepcvae/final_sequences.csv")
            elif .method == "BasicCVAE" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/basic_cvae/final_sequences.csv")
            elif .method == "SoftPrompt-MCLAMP" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/softprompt_mclamp/final_sequences.csv")
            elif .method == "HMAMP" then
                .final_sequences_csv =
                    ($run_relative + "/native_outputs/hmamp/final_sequences.csv")
            else . end
        )
        | .results_dir = ($run_relative + "/results")
        | .comparison_run = {
            run_id: $run_id,
            mode: "full",
            experiment: $experiment,
            seed_offset: $seed_offset,
            reused_third_party_outputs: false,
            generated_at: $generated_at
        }
        ' "${BASE_CONFIG}"
}

write_or_validate_config() {
    local config_path="$1"
    local run_relative="$2"
    local generated_at="$3"

    if [[ "${MODE}" == "rescore" ]]; then
        if [[ "${DRY_RUN}" == true ]]; then
            build_rescore_config "${run_relative}" "${generated_at}" >/dev/null
        else
            build_rescore_config "${run_relative}" "${generated_at}" >"${config_path}"
        fi
    else
        if [[ "${DRY_RUN}" == true ]]; then
            build_full_config "${run_relative}" "${generated_at}" >/dev/null
        else
            build_full_config "${run_relative}" "${generated_at}" >"${config_path}"
        fi
    fi
}

run_pipeline() {
    local config_path="$1"
    local iter_python=(
        conda run --no-capture-output -n iter python
    )

    cd -- "${REPOSITORY_ROOT}"
    if [[ "${MODE}" == "full" ]]; then
        run_command "${iter_python[@]}" \
            -m amp_iterative_gen.versions.baseline.analysis.compare.run_phase2 \
            --config "${config_path}"
        run_command "${iter_python[@]}" \
            -m amp_iterative_gen.versions.baseline.analysis.compare.run_phase3 \
            --config "${config_path}" \
            --stage all \
            --skip-download
        run_command "${iter_python[@]}" \
            -m amp_iterative_gen.versions.baseline.analysis.compare.run_phase4 \
            --config "${config_path}"
    fi

    run_command env CUDA_VISIBLE_DEVICES= \
        "${iter_python[@]}" \
        -m amp_iterative_gen.versions.baseline.analysis.compare.run_phase1 \
        --config "${config_path}"
    run_command "${iter_python[@]}" \
        -m amp_iterative_gen.versions.baseline.analysis.compare.make_figures \
        --config "${config_path}"
    run_from_project_root \
        conda run --no-capture-output -n iter python \
        -m pytest -q versions/baseline/analysis/compare/validation
    run_from_project_root \
        conda run --no-capture-output -n iter python \
        -m compileall -q compare
}

verify_outputs() {
    local run_root="$1"
    local results_root="${run_root}/results"
    local figure_name
    local candidate_count
    local method_count
    local expected_total

    candidate_count="$(jq -r '.comparison_candidate_count' "${run_root}/config.json")"
    method_count="$(jq -r '.methods | length' "${run_root}/config.json")"
    [[ "${candidate_count}" =~ ^[1-9][0-9]*$ ]] \
        || fail "Invalid comparison_candidate_count in run config."
    [[ "${method_count}" =~ ^[1-9][0-9]*$ ]] \
        || fail "No comparison methods are configured."
    expected_total=$((candidate_count * method_count))

    require_file "${results_root}/final_sequences.csv"
    require_file "${results_root}/summary.csv"
    for figure_name in \
        physicochemical_distributions \
        predicted_mic_hc50 \
        target_relative_mic_hemolysis_objectives \
        final_set_rates \
        posthoc_equal_size_hypervolume; do
        require_file "${results_root}/figures/${figure_name}.png"
        require_file "${results_root}/figures/${figure_name}.pdf"
    done
    [[ "$(awk 'END {print NR - 1}' "${results_root}/summary.csv")" -eq "${method_count}" ]] \
        || fail "Expected ${method_count} methods in ${results_root}/summary.csv"
    [[ "$(awk 'END {print NR - 1}' "${results_root}/final_sequences.csv")" -eq "${expected_total}" ]] \
        || fail "Expected ${expected_total} evaluated sequences."
    awk -F, -v expected="${candidate_count}" \
        'NR > 1 && $2 != expected {exit 1}' "${results_root}/summary.csv" \
        || fail "Every method must contain exactly ${candidate_count} sequences."
}

write_completion_status() {
    local run_root="$1"
    local completed_at="$2"
    local final_sequence_count

    final_sequence_count="$(
        awk 'END {print NR - 1}' "${run_root}/results/final_sequences.csv"
    )"
    jq -n \
        --arg status "completed" \
        --arg mode "${MODE}" \
        --arg experiment "${EXPERIMENT}" \
        --arg run_id "${RUN_ID}" \
        --arg source_run_id "${SOURCE_RUN_ID}" \
        --arg completed_at "${completed_at}" \
        --argjson seed_offset "${SEED_OFFSET}" \
        --argjson final_sequence_count "${final_sequence_count}" \
        '{
            status: $status,
            mode: $mode,
            experiment: $experiment,
            run_id: $run_id,
            source_run_id: (
                if $source_run_id == "" then null else $source_run_id end
            ),
            seed_offset: $seed_offset,
            final_sequence_count: $final_sequence_count,
            completed_at: $completed_at
        }' >"${run_root}/run_status.json"
}

main() {
    local experiment_root
    local run_root
    local run_relative
    local config_path
    local generated_at
    local environments_json
    local source_run_root

    parse_arguments "$@"
    validate_arguments
    require_command conda
    require_command jq
    require_command realpath
    require_command awk
    require_command git
    require_file "${BASE_CONFIG}"

    experiment_root="${PROJECT_ROOT}/versions/baseline/outputs/${EXPERIMENT}"
    run_root="${SCRIPT_DIR}/runs/${RUN_ID}"
    run_relative="versions/baseline/analysis/compare/runs/${RUN_ID}"
    config_path="${run_root}/config.json"
    generated_at="$(date --iso-8601=seconds)"

    validate_completed_experiment "${experiment_root}"
    [[ ! -e "${run_root}" ]] \
        || fail "Run directory already exists; choose a new --run-id: ${run_root}"

    environments_json="$(conda env list --json)"
    require_conda_environment iter "${environments_json}"
    if [[ "${MODE}" == "rescore" ]]; then
        source_run_root="${SCRIPT_DIR}/runs/${SOURCE_RUN_ID}"
        validate_rescore_inputs "${source_run_root}"
    else
        require_conda_environment hydramp_compare "${environments_json}"
        require_conda_environment softprompt_compare "${environments_json}"
        require_conda_environment "$(jq -r '.phase3.hmamp.environment' "${BASE_CONFIG}")" \
            "${environments_json}"
        require_conda_environment "$(jq -r '.phase4.lstm.environment' "${BASE_CONFIG}")" \
            "${environments_json}"
        require_conda_environment "$(jq -r '.phase4.pepgan.environment' "${BASE_CONFIG}")" \
            "${environments_json}"
        validate_full_inputs
    fi

    if [[ "${DRY_RUN}" == false ]]; then
        mkdir -p -- "${run_root}/logs"
        exec > >(tee -a "${run_root}/logs/run.log") 2>&1
    fi

    write_or_validate_config "${config_path}" "${run_relative}" "${generated_at}"
    printf 'Comparison mode: %s\n' "${MODE}"
    printf 'Completed experiment: %s\n' "${EXPERIMENT}"
    printf 'Run ID: %s\n' "${RUN_ID}"
    printf 'Run directory: %s\n' "${run_root}"
    if [[ "${DRY_RUN}" == true ]]; then
        printf 'Dry run only; no files will be created.\n'
    fi

    run_pipeline "${config_path}"
    if [[ "${DRY_RUN}" == true ]]; then
        printf 'Dry run completed successfully.\n'
        return
    fi

    verify_outputs "${run_root}"
    write_completion_status "${run_root}" "$(date --iso-8601=seconds)"
    printf 'Comparison completed successfully: %s\n' "${run_root}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
