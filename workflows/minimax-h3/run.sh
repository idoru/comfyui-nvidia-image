#!/usr/bin/env bash
# Headless MiniMax H3 t2v / i2v / r2v run against a local ComfyUI.
#
#   ./run.sh "a prompt" 12345
#   ./run.sh "a prompt" 12345 --width 1344 --height 768 --seconds 5 --steps 20
#   ./run.sh "a prompt" 12345 --first-frame assets/h3_i2v_sarychev_864x480.png
#   ./run.sh "a prompt with <Picture 1>" 12345 --ref-image assets/h3_r2v_sunflowers.png
#
# Any build_workflow.py flag can be passed through. Local paths given to
# --first-frame / --last-frame / --ref-image / --ref-video / --ref-audio are
# uploaded to ComfyUI first and replaced by their basenames.
#
# Prints the HOST path of the generated video, plus wall-clock and peak VRAM.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# COMFY, HOST_OUT, GPU_INDEX: the lane in $LANE (default 0), from .env; see scripts/lane.sh
. "$HERE/../../scripts/lane.sh"

[ $# -ge 2 ] || { echo "usage: $0 <prompt> <seed> [build_workflow.py flags...]"; exit 2; }
PROMPT="$1"; SEED="$2"; shift 2

PREFIX="video/H3_s${SEED}"
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2;;
    --ref-video-audio) EXTRA+=("$1"); shift;;
    *) EXTRA+=("$1" "$2"); shift 2;;
  esac
done

# ComfyUI's input/ dir lives in the container's writable layer and is wiped by a
# container recreate, so re-upload every media argument on every run.
for i in "${!EXTRA[@]}"; do
  case "${EXTRA[$i]}" in
    --first-frame|--last-frame|--ref-image|--ref-video|--ref-audio)
      P="${EXTRA[$((i+1))]}"
      [ -r "$P" ] || P="$HERE/$P"
      if [ -r "$P" ]; then
        curl -s -F "image=@$P" -F "overwrite=true" "$COMFY/upload/image" >/dev/null
        # refresh the COMBO lists /prompt validates LoadImage/LoadVideo/LoadAudio against
        curl -s "$COMFY/object_info/LoadImage" >/dev/null
        EXTRA[$((i+1))]="$(basename "$P")"
        echo "uploaded: $(basename "$P")"
      fi
      ;;
  esac
done

WF="$HERE/wf_seed${SEED}.json"
python3 "$HERE/build_workflow.py" --prompt "$PROMPT" --seed "$SEED" --prefix "$PREFIX" \
        "${EXTRA[@]+"${EXTRA[@]}"}" -o "$WF" || exit 1

PID=$(python3 - "$WF" <<'PY'
import json, os, sys, urllib.request, urllib.error
wf = json.load(open(sys.argv[1]))
body = json.dumps({"prompt": wf, "client_id": "headless-runner"}).encode()
url = os.environ.get("COMFY", "http://127.0.0.1:8188") + "/prompt"
req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
try:
    print(json.load(urllib.request.urlopen(req))["prompt_id"])
except urllib.error.HTTPError as e:
    sys.stderr.write("SUBMIT FAILED %s\n%s\n" % (e.code, e.read().decode()[:4000]))
    sys.exit(1)
PY
) || exit 1

echo "prompt_id: $PID   workflow: $WF"

# Sample VRAM on the GPU the container actually uses.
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
for _ in $(seq 1 3600); do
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
if st["status_str"] != "success":
    for m in st.get("messages", []):
        if m[0] in ("execution_error", "execution_interrupted"):
            print("ERROR:", json.dumps(m[1], indent=2)[:3000])
    sys.exit(1)
files = []
for node in h.get("outputs", {}).values():
    for img in node.get("images", []) + node.get("videos", []):
        files.append(os.path.join(host_out, img.get("subfolder", ""), img["filename"]))
print("elapsed_s: %s" % elapsed)
print("peak_vram_MiB: %s" % peak)
for f in files:
    print("OUTPUT: %s" % f)
PY
rm -f "$HISTF"
