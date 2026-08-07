#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$EXPERIMENT_ROOT"

export SEEDS="${SEEDS:-42 24 12}"
export LORA_SEEDS="${LORA_SEEDS:-$SEEDS}"
export EXPERIMENT_PYTHON="${EXPERIMENT_PYTHON:-$EXPERIMENT_ROOT/.venv/bin/python}"

echo "[1/3] Syncing the locked Python environment"
uv sync --dev --frozen

echo "[2/3] Running all experiment regimes with seeds: $SEEDS"
"$EXPERIMENT_ROOT/scripts/run_all.sh"

echo "[3/3] Building cross-regime analysis outputs"
"$EXPERIMENT_ROOT/scripts/analyze_regimes.sh"

echo "All experiments and analysis completed."
