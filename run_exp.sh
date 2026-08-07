#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$EXPERIMENT_ROOT"

export SEEDS="${SEEDS:-42 24 12}"
export LORA_SEEDS="${LORA_SEEDS:-$SEEDS}"
export SPLIT_SEED="${SPLIT_SEED:-1234}"
export EXPERIMENT_PYTHON="${EXPERIMENT_PYTHON:-$EXPERIMENT_ROOT/.venv/bin/python}"

echo "[1/4] Syncing the locked Python environment"
uv sync --dev --frozen

echo "[2/4] Preparing official pretrained model code and weights"
"$EXPERIMENT_ROOT/scripts/setup_models.sh"

echo "[3/4] Running all experiment regimes with seeds: $SEEDS (fixed split seed: $SPLIT_SEED)"
"$EXPERIMENT_ROOT/scripts/run_all.sh"

echo "[4/4] Building analysis and the single experiment_results.json package"
"$EXPERIMENT_ROOT/scripts/analyze_regimes.sh"

echo "All experiments and analysis completed."
