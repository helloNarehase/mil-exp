#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

OUTPUT_DIR="${UPPERBOUND_OUTPUT_DIR:-$EXPERIMENT_ROOT/outputs_upperbound}"
FEATURE_DIR="${FROZEN_OUTPUT_DIR:-$EXPERIMENT_ROOT/outputs}"

for seed in ${SEEDS}; do
  run_experiment_python "$seed" -m mil.train_upperbound \
    --data-root "$DATA_ROOT" \
    --feature-dir "$FEATURE_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --encoders "${BACKBONE_ARGS[@]}" \
    --heads "${DENSE_HEAD_ARGS[@]}" \
    --tuning frozen \
    --epochs "$EPOCHS" \
    --batch-size "$TRAIN_BATCH_SIZE" \
    --scheduler "$SCHEDULER" \
    "${SKIP_COMPLETED_ARGS[@]}" \
    --split-seed "$SPLIT_SEED" \
    --seed "$seed"
done
