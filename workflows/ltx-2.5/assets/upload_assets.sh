#!/usr/bin/env bash
# Upload the prepared inputs to a ComfyUI server's input/ directory over HTTP.
#
# LoadImage.image and LoadVideo.file are COMBO inputs enumerated from that
# directory, so a workflow naming a file that is not there fails validation
# before it ever reaches the GPU. Lane 0's input/ is in the container's writable
# layer and is wiped by a recreate: re-run this after one. The run*.sh helpers
# upload what they use on every run, so only direct JSON submission needs it.
#
#   LANE=1 ./upload_assets.sh       # or COMFY=http://host:8188
set -euo pipefail
cd "$(dirname "$0")"
. ../../../scripts/lane.sh
for f in iclora_*; do
  [ -f "$f" ] || continue
  curl -fsS -F "image=@$f" -F "overwrite=true" "$COMFY/upload/image" >/dev/null
  echo "  -> $f"
done
