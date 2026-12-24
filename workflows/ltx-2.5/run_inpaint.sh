#!/usr/bin/env bash
# Inpaint (regenerate a masked region of a video) at the ratified settings.
#   ./run_inpaint.sh "a prompt" 7105 [--mask other_mask.mp4] [flags...]
# The mask video is white = inpaint, black = keep, same frame count as the source.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/run_iclora.sh" inpaint "$1" "$2" \
  --video iclora_inpaint_1024x576.mp4 --mask iclora_inpaint_mask_1024x576.mp4 \
  --short-side 576 "${@:3}"
