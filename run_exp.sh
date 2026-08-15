#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$EXPERIMENT_ROOT"

export SEEDS="${SEEDS:-42 24 12}"
# LoRA/UB-LoRA use one representative seed. Override with LORA_SEED=<seed>.
export LORA_SEED="${LORA_SEED:-42}"
export SPLIT_SEED="${SPLIT_SEED:-1234}"
export EXPERIMENT_PYTHON="${EXPERIMENT_PYTHON:-$EXPERIMENT_ROOT/.venv/bin/python}"
# Existing projected-objective runs keep their original names and are reused by
# --skip-completed; only these new direct variants are added to the sweep.
export OBJECTIVES="${OBJECTIVES:-none nce nce_balanced lejepa nce_direct lejepa_direct}"

echo "[1/4] Syncing the locked Python environment"
uv sync --dev --frozen

echo "[2/4] Preparing official pretrained model code and weights"
"$EXPERIMENT_ROOT/scripts/setup_models.sh"

echo "[3/4] Auto-detecting GPUs and scheduling experiment jobs"
"$EXPERIMENT_PYTHON" "$EXPERIMENT_ROOT/scripts/run_parallel.py"

echo "[4/4] Building analysis and the single experiment_results.json package"
"$EXPERIMENT_ROOT/scripts/analyze_regimes.sh"

echo "All experiments and analysis completed."
