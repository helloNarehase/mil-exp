#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE_MODELS_ROOT="${BASE_MODELS_ROOT:-$EXPERIMENT_ROOT/base_models}"

EUPE_REPO="$BASE_MODELS_ROOT/eupe/EUPE"
EUPE_WEIGHTS="$BASE_MODELS_ROOT/eupe/weights/EUPE-ViT-B.pt"
TIPS_REPO="$BASE_MODELS_ROOT/tipsv2/tips"
TIPS_WEIGHTS="$TIPS_REPO/pytorch/checkpoints/tips_v2_oss_b14_vision.npz"

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Required command not found: $1" >&2
    exit 2
  fi
}

clone_if_missing() {
  local url="$1"
  local target="$2"
  if [[ -d "$target/.git" ]]; then
    echo "Using existing repository: $target"
    return
  fi
  if [[ -e "$target" ]]; then
    echo "Cannot clone into existing non-git path: $target" >&2
    exit 2
  fi
  mkdir -p "$(dirname "$target")"
  git clone --depth 1 "$url" "$target"
}

download_if_missing() {
  local url="$1"
  local target="$2"
  if [[ -s "$target" ]]; then
    echo "Using existing checkpoint: $target"
    return
  fi
  mkdir -p "$(dirname "$target")"
  curl --fail --location --retry 3 --continue-at - --output "$target.part" "$url"
  mv "$target.part" "$target"
}

require_command git
require_command curl

clone_if_missing "https://github.com/facebookresearch/EUPE.git" "$EUPE_REPO"
download_if_missing \
  "https://huggingface.co/facebook/EUPE-ViT-B/resolve/main/EUPE-ViT-B.pt" \
  "$EUPE_WEIGHTS"

clone_if_missing "https://github.com/google-deepmind/tips.git" "$TIPS_REPO"
download_if_missing \
  "https://storage.googleapis.com/tips_data/v2_0/checkpoints/pytorch/tips_v2_oss_b14_vision.npz" \
  "$TIPS_WEIGHTS"

echo "Official EUPE and TIPSv2 models are ready under $BASE_MODELS_ROOT"
