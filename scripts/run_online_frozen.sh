#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

OUTPUT_DIR="${FINETUNE_OUTPUT_DIR:-$EXPERIMENT_ROOT/outputs_finetune}"

for seed in ${SEEDS}; do
  run_experiment_python "$seed" -m mil.train_finetune \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --encoders "${BACKBONE_ARGS[@]}" \
    --models "${MIL_HEAD_ARGS[@]}" \
    --tuning frozen \
    --objective "${OBJECTIVE_ARGS[@]}" \
    --epochs "$EPOCHS" \
    --batch-size "$TRAIN_BATCH_SIZE" \
    --grad-accum-steps "$FINETUNE_GRAD_ACCUM_STEPS" \
    --scheduler "$SCHEDULER" \
    --objective-weight "$OBJECTIVE_WEIGHT" \
    --info-nce-temp "$INFO_NCE_TEMP" \
    --info-nce-top-k-percent "$INFO_NCE_TOP_K_PERCENT" \
    --info-nce-negative-tokens "$INFO_NCE_NEGATIVE_TOKENS" \
    --info-nce-projection-dim "$INFO_NCE_PROJECTION_DIM" \
    --lejepa-num-slices "$LEJEPA_NUM_SLICES" \
    --lejepa-tokens-per-bag "$LEJEPA_TOKENS_PER_BAG" \
    "${SKIP_COMPLETED_ARGS[@]}" \
    --split-seed "$SPLIT_SEED" \
    --seed "$seed"
done
