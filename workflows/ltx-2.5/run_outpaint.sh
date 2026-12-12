#!/usr/bin/env bash
# Outpaint (extend the canvas) at the ratified settings: 576x768 -> 1344x768.
#   ./run_outpaint.sh "a prompt" 7106 [--target-width N --target-height N] [flags...]
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/run_iclora.sh" outpaint "$1" "$2" \
  --video iclora_outpaint_576x768.mp4 --short-side 576 \
  --target-width 1344 --target-height 768 "${@:3}"
