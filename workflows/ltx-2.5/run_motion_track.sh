#!/usr/bin/env bash
# Motion-Track (still + drawn tracks -> video) at the ratified settings.
#   ./run_motion_track.sh "a prompt" 7107 [--tracks other.json] [flags...]
# Author tracks with assets/make_tracks.py; the shipped default is a left-to-right
# sweep over the 1024x576 still.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/run_iclora.sh" motion_track "$1" "$2" \
  --image iclora_track_1024x576.png --short-side 576 --length 121 \
  --tracks "$HERE/assets/tracks_sweep_1024x576.json" "${@:3}"
