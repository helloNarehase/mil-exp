#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

"$EXPERIMENT_PYTHON" "$EXPERIMENT_ROOT/analysis/analyze_regimes.py" \
  --root "$EXPERIMENT_ROOT" \
  --output-dir "$EXPERIMENT_ROOT/analysis/outputs" \
  --package-output "$EXPERIMENT_ROOT/experiment_results.json"
