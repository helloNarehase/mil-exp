#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_CONFIG="$EXPERIMENT_ROOT/configs/default.env"

if [[ -f "$DEFAULT_CONFIG" ]]; then
  # shellcheck disable=SC1090
  source "$DEFAULT_CONFIG"
fi

EXPERIMENT_PYTHON="${EXPERIMENT_PYTHON:-$EXPERIMENT_ROOT/.venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-$EXPERIMENT_ROOT/data}"

if [[ ! -x "$EXPERIMENT_PYTHON" ]]; then
  echo "Python executable not found: $EXPERIMENT_PYTHON" >&2
  echo "Run 'uv sync --dev' or set EXPERIMENT_PYTHON." >&2
  exit 2
fi

run_experiment_python() {
  local experiment_seed="$1"
  shift
  env \
    PYTHONHASHSEED="$experiment_seed" \
    CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
    OMP_NUM_THREADS="${MIL_CPU_THREADS:-1}" \
    MKL_NUM_THREADS="${MIL_CPU_THREADS:-1}" \
    OPENBLAS_NUM_THREADS="${MIL_CPU_THREADS:-1}" \
    NUMEXPR_NUM_THREADS="${MIL_CPU_THREADS:-1}" \
    NVIDIA_TF32_OVERRIDE=0 \
    TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 \
    MIL_STRICT_REPRODUCIBILITY=1 \
    "$EXPERIMENT_PYTHON" "$@"
}

read -r -a BACKBONE_ARGS <<< "${BACKBONES}"
read -r -a MIL_HEAD_ARGS <<< "${MIL_HEADS}"
read -r -a DENSE_HEAD_ARGS <<< "${DENSE_HEADS}"
read -r -a OBJECTIVE_ARGS <<< "${OBJECTIVES}"

SKIP_COMPLETED_ARGS=()
if [[ "${SKIP_COMPLETED,,}" =~ ^(1|true|yes|on)$ ]]; then
  SKIP_COMPLETED_ARGS+=(--skip-completed)
fi
