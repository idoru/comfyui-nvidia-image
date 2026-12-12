#!/usr/bin/env bash
# Union-Control (structural control from a reference video) at the ratified settings.
#   ./run_union_control.sh "a prompt" 7102 [--control pose|canny] [flags...]
# Reference: iclora_union_768x576.mp4 (768x576, 121 frames). Depth is the default
# and the verified-strongest annotator; --control pose also verified.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/run_iclora.sh" union_control "$1" "$2" \
  --video iclora_union_768x576.mp4 --short-side 576 --control depth "${@:3}"
