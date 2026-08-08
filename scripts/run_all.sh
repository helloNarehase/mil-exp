#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

"$SCRIPT_DIR/run_frozen.sh"
if [[ "${RUN_ONLINE_FROZEN:-0}" =~ ^(1|true|yes|on)$ ]]; then
  "$SCRIPT_DIR/run_online_frozen.sh"
fi
"$SCRIPT_DIR/run_upperbound.sh"
"$SCRIPT_DIR/run_lora.sh"
"$SCRIPT_DIR/run_upperbound_lora.sh"
