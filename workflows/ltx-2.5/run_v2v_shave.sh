#!/usr/bin/env bash
# V2V Instant-Shave at the ratified settings.
#   ./run_v2v_shave.sh "a prompt" 7101 [flags...]
# NOTE --lora-strength 1.6, NOT the template's 1.0. At 1.0 and 1.2 the LoRA is a
# measured no-op: the beard is not removed. See ltx25_iclora_v2v_shave.md.
# Input: assets/make_shave_source.sh generates iclora_shave_960x544.mp4 first.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/run_iclora.sh" v2v_shave "$1" "$2" \
  --video iclora_shave_960x544.mp4 --short-side 544 --lora-strength 1.6 "${@:3}"
