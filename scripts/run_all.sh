#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

"$SCRIPT_DIR/run_frozen.sh"
"$SCRIPT_DIR/run_online_frozen.sh"
"$SCRIPT_DIR/run_upperbound.sh"
"$SCRIPT_DIR/run_lora.sh"
