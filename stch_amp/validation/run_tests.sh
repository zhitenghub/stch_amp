#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REPOSITORY_DIR="$(cd -- "${PROJECT_DIR}/.." && pwd)"

export PYTHONHASHSEED="${PYTHONHASHSEED:-1688}"
export TF_DETERMINISTIC_OPS="${TF_DETERMINISTIC_OPS:-1}"
export TF_CUDNN_DETERMINISTIC="${TF_CUDNN_DETERMINISTIC:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ "${CONDA_DEFAULT_ENV:-}" != "iter" ]]; then
  printf 'Activate the iter environment first: conda activate iter\n' >&2
  exit 1
fi

export LD_LIBRARY_PATH="$(python - <<'PY_CUDA'
import os
import sysconfig
from pathlib import Path
paths = [str(path) for path in sorted((Path(sysconfig.get_path("purelib")) / "nvidia").glob("*/lib"))]
paths.extend(path for path in os.environ.get("LD_LIBRARY_PATH", "").split(":") if path)
print(":".join(dict.fromkeys(paths)))
PY_CUDA
)"

cd "${REPOSITORY_DIR}"
python -m pytest -q "${PROJECT_DIR}/validation"
