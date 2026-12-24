#!/usr/bin/env bash
# Ingredients (reference sheet -> video carrying its elements) at the ratified settings.
#   ./run_ingredients.sh "a prompt naming the sheet elements by position" 7108 [flags...]
# The sheet's aspect ratio becomes the video's aspect ratio.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/run_iclora.sh" ingredients "$1" "$2" \
  --image iclora_sheet_960x544.png --short-side 544 --length 121 "${@:3}"
