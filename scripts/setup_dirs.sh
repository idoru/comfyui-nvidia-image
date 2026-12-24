#!/usr/bin/env bash
# Create the host directories compose.yaml bind-mounts, as the current user.
# Docker would otherwise create missing ones as root, and ComfyUI (uid 1000 in
# the container) could not write to them. Reads .env like compose does.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/lane.sh"

dirs=("$COMFY_MODELS_DIR"
      "$(_abs "${COMFY_OUTPUT_DIR:-./output}")"
      "$(_abs "${COMFY_USER_DIR:-./user}")"
      "$(_abs "${COMFY_TRITON_CACHE_DIR:-./triton-cache}")")
if [[ ",${COMPOSE_PROFILES:-}," == *,dual,* ]]; then
  dirs+=("$(_abs "${COMFY_OUTPUT_DIR_1:-./output-1}")"
         "$(_abs "${COMFY_INPUT_DIR_1:-./input-1}")"
         "$(_abs "${COMFY_USER_DIR_1:-./user-1}")")
fi

if [[ -n "${COMFY_MODELS_MOUNT:-}" ]] && ! mountpoint -q "$COMFY_MODELS_MOUNT"; then
  echo "ERROR: COMFY_MODELS_MOUNT=$COMFY_MODELS_MOUNT is not mounted" >&2
  exit 1
fi
for d in "${dirs[@]}"; do
  mkdir -p "$d"
  owner=$(stat -c %u "$d")
  [[ "$owner" == 1000 ]] || echo "warning: $d is owned by uid $owner; ComfyUI runs as uid 1000 (chown 1000:1000 it)" >&2
  echo "  $d"
done
