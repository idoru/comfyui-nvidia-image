# Sourced, not run: host settings for the scripts in this repo.
# shellcheck shell=bash
#
#   . "$REPO/scripts/lane.sh"
#
# Loads $REPO/.env (see .env.example) without overriding variables already set
# in the environment, then derives the connection for one ComfyUI lane:
#
#   LANE        0 (`comfyui`, :8188, default) or 1 (`comfyui-1`, :8189)
#   COMFY       server URL                 default http://127.0.0.1:8188 / :8189
#   HOST_OUT    the lane's output dir      default COMFY_OUTPUT_DIR / COMFY_OUTPUT_DIR_1
#   GPU_INDEX   host GPU the lane runs on  default COMFY_GPU / COMFY_GPU_1
#
# Each of COMFY, HOST_OUT and GPU_INDEX can still be set directly, e.g. to
# reach a server on another machine. workflows/lib/lanes.py is the Python twin.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -f "$REPO/.env" ]; then
  while IFS= read -r _line || [ -n "$_line" ]; do
    case "$_line" in ''|'#'*) continue ;; esac
    _key="${_line%%=*}"; _val="${_line#*=}"
    _val="${_val%\"}"; _val="${_val#\"}"; _val="${_val%\'}"; _val="${_val#\'}"
    [[ "$_key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    [ -z "${!_key+x}" ] && export "$_key=$_val"
  done < "$REPO/.env"
  unset _line _key _val
fi

_abs() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$REPO" "${1#./}" ;; esac; }

COMFY_MODELS_DIR="$(_abs "${COMFY_MODELS_DIR:-./models}")"
LANE="${LANE:-0}"
case "$LANE" in
  0) COMFY="${COMFY:-http://127.0.0.1:8188}"
     HOST_OUT="${HOST_OUT:-$(_abs "${COMFY_OUTPUT_DIR:-./output}")}"
     GPU_INDEX="${GPU_INDEX:-${COMFY_GPU:-0}}" ;;
  1) COMFY="${COMFY:-http://127.0.0.1:8189}"
     HOST_OUT="${HOST_OUT:-$(_abs "${COMFY_OUTPUT_DIR_1:-./output-1}")}"
     GPU_INDEX="${GPU_INDEX:-${COMFY_GPU_1:-1}}" ;;
  *) echo "LANE must be 0 or 1, not '$LANE'" >&2; return 2 2>/dev/null || exit 2 ;;
esac
export REPO LANE COMFY HOST_OUT GPU_INDEX COMFY_MODELS_DIR
