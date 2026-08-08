#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/_common.sh"

OUTPUT_DIR="${UPPERBOUND_OUTPUT_DIR:-$EXPERIMENT_ROOT/outputs_upperbound}"

# UB-LoRA follows the same one-seed policy as weakly supervised LoRA.
# Override at launch with LORA_SEED=<seed>; this is not a shared default setting.
LORA_SEED="${LORA_SEED:-42}"

run_experiment_python "$LORA_SEED" -m mil.train_upperbound \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --encoders "${BACKBONE_ARGS[@]}" \
  --heads "${DENSE_HEAD_ARGS[@]}" \
  --tuning lora4 lora8 \
  --epochs "$EPOCHS" \
  --batch-size "$FINETUNE_BATCH_SIZE" \
  --scheduler "$SCHEDULER" \
  "${SKIP_COMPLETED_ARGS[@]}" \
  --split-seed "$SPLIT_SEED" \
  --seed "$LORA_SEED"
