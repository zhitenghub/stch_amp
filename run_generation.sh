#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if (($# != 1)); then
  printf 'Usage: bash %s {--check|experiment_NN}\n' "$0" >&2
  exit 2
fi
cd "${PROJECT_DIR}"
sha256sum --check --quiet records/current_source.sha256
sha256sum --check --quiet records/current_shared_assets.sha256
if [[ "$1" == '--check' ]]; then
  printf 'STCH-AMP source and shared assets verified. No training started.\n'
  exit 0
fi
if [[ ! "$1" =~ ^experiment_[0-9]+$ ]]; then
  printf 'Use an experiment name in the form experiment_NN, for example experiment_17.\n' >&2
  exit 2
fi
exec bash "${PROJECT_DIR}/stch_amp/run.sh" --experiment "$1"
