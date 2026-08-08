#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

OUTPUT_DIR="${FROZEN_OUTPUT_DIR:-$EXPERIMENT_ROOT/outputs}"

# DPT upper-bound jobs for the three seeds can run concurrently. Build the
# versioned four-layer cache once in the serialized backbone cache phase first.
if [[ " ${DENSE_HEADS} " == *" dpt "* ]]; then
  "$EXPERIMENT_PYTHON" -m mil.train_upperbound \
    --data-root "$DATA_ROOT" \
    --feature-dir "$OUTPUT_DIR" \
    --encoders "${BACKBONE_ARGS[@]}" \
    --heads dpt \
    --split-seed "$SPLIT_SEED" \
    --cache-only
fi

for seed in ${SEEDS}; do
  "$EXPERIMENT_PYTHON" -m mil.train \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --encoders "${BACKBONE_ARGS[@]}" \
    --models "${MIL_HEAD_ARGS[@]}" \
    --epochs "$EPOCHS" \
    --batch-size "$TRAIN_BATCH_SIZE" \
    --scheduler "$SCHEDULER" \
    --objective "${OBJECTIVE_ARGS[@]}" \
    --objective-weight "$OBJECTIVE_WEIGHT" \
    --info-nce-temp "$INFO_NCE_TEMP" \
    --info-nce-top-k-percent "$INFO_NCE_TOP_K_PERCENT" \
    --info-nce-negative-tokens "$INFO_NCE_NEGATIVE_TOKENS" \
    --info-nce-projection-dim "$INFO_NCE_PROJECTION_DIM" \
    --lejepa-num-slices "$LEJEPA_NUM_SLICES" \
    "${SKIP_COMPLETED_ARGS[@]}" \
    --split-seed "$SPLIT_SEED" \
    --seed "$seed"
done
