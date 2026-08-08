#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE_MODELS_ROOT="${BASE_MODELS_ROOT:-$EXPERIMENT_ROOT/base_models}"

EUPE_REPO="$BASE_MODELS_ROOT/eupe/EUPE"
EUPE_WEIGHTS="$BASE_MODELS_ROOT/eupe/weights/EUPE-ViT-B.pt"
TIPS_REPO="$BASE_MODELS_ROOT/tipsv2/tips"
TIPS_WEIGHTS="$TIPS_REPO/pytorch/checkpoints/tips_v2_oss_b14_vision.npz"
EUPE_COMMIT="f6cdf04d82b97009941a27e9bed3ca17ac7e0366"
TIPS_COMMIT="71674ec65f8e97a067966c6d3fb9665f2df2d98e"
EUPE_SHA256="fcdb6b9e1c467962bb0a50b983d0fb4cec56674f32fc51d3359001677abc6922"
TIPS_SHA256="3cb3d9ce3509898e16bfed69ab2cbd5f303c35c9bc242a2a90c8799b393b23e6"

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Required command not found: $1" >&2
    exit 2
  fi
}

checkout_pinned_repo() {
  local url="$1"
  local target="$2"
  local commit="$3"
  local runtime_path="$4"
  local allowed_untracked="${5:-}"
  if [[ -d "$target/.git" ]]; then
    echo "Using existing repository: $target"
  elif [[ -e "$target" ]]; then
    echo "Cannot clone into existing non-git path: $target" >&2
    exit 2
  else
    mkdir -p "$(dirname "$target")"
    git clone --filter=blob:none "$url" "$target"
  fi
  local actual
  actual="$(git -C "$target" rev-parse HEAD)"
  if [[ "$actual" == "$commit" ]]; then
    echo "Verified repository commit: $commit"
  else
    if ! git -C "$target" cat-file -e "$commit^{commit}" 2>/dev/null; then
      git -C "$target" fetch --depth 1 origin "$commit"
    fi
    if ! git -C "$target" checkout --detach --quiet "$commit"; then
      echo "Cannot move $target from $actual to $commit without overwriting local changes." >&2
      echo "Move or commit the conflicting changes, then rerun setup_models.sh." >&2
      exit 2
    fi
  fi
  actual="$(git -C "$target" rev-parse HEAD)"
  if [[ "$actual" != "$commit" ]]; then
    echo "Repository pin verification failed for $target: $actual" >&2
    exit 2
  fi
  if ! git -C "$target" diff --quiet -- "$runtime_path" || \
     ! git -C "$target" diff --cached --quiet -- "$runtime_path"; then
    echo "Pinned repository has local modifications in runtime source '$runtime_path': $target" >&2
    exit 2
  fi
  local untracked
  untracked="$(git -C "$target" ls-files --others --exclude-standard -- "$runtime_path")"
  if [[ -n "$allowed_untracked" ]]; then
    untracked="$(printf '%s\n' "$untracked" | grep -vxF "$allowed_untracked" || true)"
  fi
  if [[ -n "$untracked" ]]; then
    echo "Pinned repository has untracked runtime source files in '$runtime_path':" >&2
    printf '%s\n' "$untracked" >&2
    exit 2
  fi
}

download_verified() {
  local url="$1"
  local target="$2"
  local expected_sha256="$3"
  if [[ -s "$target" ]]; then
    if echo "$expected_sha256  $target" | sha256sum --check --status; then
      echo "Using verified checkpoint: $target"
      return
    fi
    echo "Checkpoint checksum mismatch: $target" >&2
    exit 2
  fi
  mkdir -p "$(dirname "$target")"
  curl --fail --location --retry 3 --continue-at - --output "$target.part" "$url"
  if ! echo "$expected_sha256  $target.part" | sha256sum --check --status; then
    echo "Downloaded checkpoint checksum mismatch: $target.part" >&2
    exit 2
  fi
  mv "$target.part" "$target"
}

require_command git
require_command curl
require_command sha256sum

checkout_pinned_repo "https://github.com/facebookresearch/EUPE.git" "$EUPE_REPO" "$EUPE_COMMIT" "."
download_verified \
  "https://huggingface.co/facebook/EUPE-ViT-B/resolve/main/EUPE-ViT-B.pt" \
  "$EUPE_WEIGHTS" "$EUPE_SHA256"

checkout_pinned_repo \
  "https://github.com/google-deepmind/tips.git" "$TIPS_REPO" "$TIPS_COMMIT" \
  "pytorch" "pytorch/checkpoints/tips_v2_oss_b14_vision.npz"
download_verified \
  "https://storage.googleapis.com/tips_data/v2_0/checkpoints/pytorch/tips_v2_oss_b14_vision.npz" \
  "$TIPS_WEIGHTS" "$TIPS_SHA256"

echo "Official EUPE and TIPSv2 models are ready under $BASE_MODELS_ROOT"
