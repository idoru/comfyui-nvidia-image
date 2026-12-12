#!/usr/bin/env bash
# Headless LTX-2.5 T2V / I2V run against a local ComfyUI.
#
#   ./run.sh "a prompt" 12345                                  # single-stage t2v
#   ./run.sh "a prompt" 12345 --two-stage                      # two-stage
#   ./run.sh "a prompt" 12345 --image beach.png                # i2v
#   ./run.sh "a prompt" 12345 --width 1280 --height 704 --seconds 5
#
# Any build_workflow.py flag can be passed through. Prints the HOST path of the
# generated video, wall-clock seconds, and peak VRAM on the GPU the container uses.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# COMFY, HOST_OUT, GPU_INDEX: the lane in $LANE (default 0), from .env; see scripts/lane.sh
. "$HERE/../../scripts/lane.sh"

[ $# -ge 2 ] || { echo "usage: $0 <prompt> <seed> [build_workflow.py flags...]"; exit 2; }
PROMPT="$1"; SEED="$2"; shift 2

PREFIX=""
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2;;
    --two-stage|--enhance) EXTRA+=("$1"); shift;;
    *) EXTRA+=("$1" "$2"); shift 2;;
  esac
done
if [ -z "$PREFIX" ]; then
  TAG="single"; for a in "${EXTRA[@]+"${EXTRA[@]}"}"; do [ "$a" = "--two-stage" ] && TAG="two"; done
  PREFIX="video/LTX25_${TAG}_s${SEED}"
fi

# If --image points at a readable local file, upload it and use its basename.
# ComfyUI's input/ dir is NOT bind-mounted, so it is wiped by a container restart;
# re-uploading every run makes the recipe self-contained.
for i in "${!EXTRA[@]}"; do
  if [ "${EXTRA[$i]}" = "--image" ]; then
    IMG="${EXTRA[$((i+1))]}"
    [ -r "$IMG" ] || IMG="$HERE/$IMG"
    if [ -r "$IMG" ]; then
      curl -s -F "image=@$IMG" -F "overwrite=true" "$COMFY/upload/image" >/dev/null \
        && curl -s "$COMFY/object_info/LoadImage" >/dev/null   # refresh validation list
      EXTRA[$((i+1))]="$(basename "$IMG")"
      echo "uploaded: $(basename "$IMG")"
    fi
  fi
done

WF="$HERE/wf_${SEED}_$(echo "$PREFIX" | tr '/' '_').json"
python3 "$HERE/build_workflow.py" --prompt "$PROMPT" --seed "$SEED" --prefix "$PREFIX" \
        "${EXTRA[@]+"${EXTRA[@]}"}" -o "$WF" || exit 1

PID=$(python3 - "$WF" <<'PY'
import json, os, sys, urllib.request, urllib.error
wf = json.load(open(sys.argv[1]))
body = json.dumps({"prompt": wf, "client_id": "ltx25-runner"}).encode()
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

PEAKF=$(mktemp)
( P=0; while :; do
    M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_INDEX" 2>/dev/null)
    [[ "$M" =~ ^[0-9]+$ ]] && [ "$M" -gt "$P" ] && { P=$M; echo "$P" > "$PEAKF"; }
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
PEAK=$(cat "$PEAKF" 2>/dev/null || echo 0); rm -f "$PEAKF"

[ -z "$STATUS" ] && { echo "TIMEOUT waiting for $PID"; exit 1; }

HISTF=$(mktemp); printf '%s' "$STATUS" > "$HISTF"
python3 - "$PID" "$HOST_OUT" "$ELAPSED" "$PEAK" "$HISTF" <<'PY'
import json, sys, os
pid, host_out, elapsed, peak, histf = sys.argv[1:6]
h = json.load(open(histf))[pid]
st = h["status"]
print("status: %s" % st["status_str"])
print("elapsed_s: %s" % elapsed)
print("peak_vram_MiB: %s" % peak)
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
