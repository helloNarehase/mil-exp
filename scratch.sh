#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$EXPERIMENT_ROOT"

uv sync --dev --frozen
"$EXPERIMENT_ROOT/scripts/setup_models.sh"

source "$EXPERIMENT_ROOT/scripts/_common.sh"

SCRATCH_SEED="${SCRATCH_SEED:-42}"
SCRATCH_OUTPUT="${SCRATCH_OUTPUT:-$EXPERIMENT_ROOT/scratch_random.yml}"
read -r -a SCRATCH_HEAD_ARGS <<< "${MIL_HEADS} ${DENSE_HEADS}"

run_experiment_python "$SCRATCH_SEED" -m mil.scratch_random \
  --data-root "$DATA_ROOT" \
  --feature-dir "${FROZEN_OUTPUT_DIR:-$EXPERIMENT_ROOT/outputs}" \
  --output "$SCRATCH_OUTPUT" \
  --encoders "${BACKBONE_ARGS[@]}" \
  --heads "${SCRATCH_HEAD_ARGS[@]}" \
  --seed "$SCRATCH_SEED" \
  --split-seed "$SPLIT_SEED" \
  --batch-size "$TRAIN_BATCH_SIZE"
