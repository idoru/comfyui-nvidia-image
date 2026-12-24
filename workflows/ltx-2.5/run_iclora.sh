#!/usr/bin/env bash
# Headless LTX-2.5 IC-LoRA run against a local ComfyUI.
#
#   ./run_iclora.sh <workflow> "a prompt" <seed> [build_iclora_workflow.py flags...]
#
# <workflow> is one of union_control, v2v_shave, outpaint, motion_track, inpaint,
# ingredients.  The six run_<workflow>.sh wrappers call this with the ratified
# asset and knobs already pinned; use this directly to change them.
#
# Prints the HOST path of every output, wall-clock seconds, peak VRAM on the GPU
# the container uses, and the lowest host RAM seen during the run (host RAM is the
# binding constraint on this box, not VRAM).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# COMFY, HOST_OUT, GPU_INDEX: the lane in $LANE (default 0), from .env; see scripts/lane.sh
. "$HERE/../../scripts/lane.sh"

[ $# -ge 3 ] || { echo "usage: $0 <workflow> <prompt> <seed> [flags...]"; exit 2; }
WFNAME="$1"; PROMPT="$2"; SEED="$3"; shift 3

PREFIX="video/LTX25_${WFNAME}_s${SEED}"
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2;;
    --enhance|--no-audio-ref|--single-stage) EXTRA+=("$1"); shift;;
    *) EXTRA+=("$1" "$2"); shift 2;;
  esac
done

# ComfyUI/input is in the container's writable layer and is wiped by a recreate,
# so re-upload the prepared assets every run. Pure I/O; queues nothing.
"$HERE/assets/upload_assets.sh" >/dev/null || { echo "uploading assets to $COMFY failed" >&2; exit 1; }
curl -s "$COMFY/object_info/LoadVideo" >/dev/null   # refresh the combo lists

WF="$HERE/wf_${SEED}_$(echo "$PREFIX" | tr '/' '_').json"
python3 "$HERE/build_iclora_workflow.py" "$WFNAME" --prompt "$PROMPT" --seed "$SEED" \
        --prefix "$PREFIX" "${EXTRA[@]+"${EXTRA[@]}"}" -o "$WF" || exit 1

PID=$(python3 - "$WF" <<'PY'
import json, os, sys, urllib.request, urllib.error
wf = json.load(open(sys.argv[1]))
body = json.dumps({"prompt": wf, "client_id": "ltx25-iclora-runner"}).encode()
url = os.environ.get("COMFY", "http://127.0.0.1:8188") + "/prompt"
req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
try:
    print(json.load(urllib.request.urlopen(req))["prompt_id"])
except urllib.error.HTTPError as e:
    sys.stderr.write("SUBMIT REJECTED %s\n%s\n" % (e.code, e.read().decode()[:6000]))
    sys.exit(1)
except OSError as e:
    sys.stderr.write("SUBMIT FAILED: cannot reach %s (%s)\n" % (url, e))
    sys.exit(1)
PY
) || exit 1

echo "prompt_id: $PID   workflow: $WF"

PEAKF=$(mktemp); RAMF=$(mktemp)
( P=0; R=9999999; while :; do
    M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_INDEX" 2>/dev/null)
    [[ "$M" =~ ^[0-9]+$ ]] && [ "$M" -gt "$P" ] && { P=$M; echo "$P" > "$PEAKF"; }
    F=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [[ "$F" =~ ^[0-9]+$ ]] && [ "$F" -lt "$R" ] && { R=$F; echo "$R" > "$RAMF"; }
    sleep 2
  done ) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

START=$(date +%s)
STATUS=""
for _ in $(seq 1 5400); do
  H=$(curl -s "$COMFY/history/$PID")
  [ "$H" != "{}" ] && [ -n "$H" ] && { STATUS="$H"; break; }
  sleep 2
done
ELAPSED=$(( $(date +%s) - START ))
kill $SAMPLER 2>/dev/null
PEAK=$(cat "$PEAKF" 2>/dev/null || echo 0)
MINRAM=$(cat "$RAMF" 2>/dev/null || echo 0)
rm -f "$PEAKF" "$RAMF"

[ -z "$STATUS" ] && { echo "TIMEOUT waiting for $PID"; exit 1; }

HISTF=$(mktemp); printf '%s' "$STATUS" > "$HISTF"
python3 - "$PID" "$HOST_OUT" "$ELAPSED" "$PEAK" "$HISTF" "$MINRAM" <<'PY'
import json, sys, os
pid, host_out, elapsed, peak, histf, minram = sys.argv[1:7]
h = json.load(open(histf))[pid]
st = h["status"]
print("status: %s" % st["status_str"])
print("elapsed_s: %s" % elapsed)
print("peak_vram_MiB: %s" % peak)
print("min_host_ram_available_MiB: %s" % minram)
if st["status_str"] != "success":
    for m in st.get("messages", []):
        if m[0] in ("execution_error", "execution_interrupted"):
            print("ERROR:", json.dumps(m[1], indent=2)[:4000])
    sys.exit(1)
for node in h.get("outputs", {}).values():
    for f in node.get("images", []) + node.get("videos", []):
        print("OUTPUT: %s" % os.path.join(host_out, f.get("subfolder", ""), f["filename"]))
PY
RC=$?
rm -f "$HISTF"
exit $RC
