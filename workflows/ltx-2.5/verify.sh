#!/usr/bin/env bash
# Verify a generated video is genuinely valid: streams, duration, frame count,
# non-black content, actual motion, and audio presence/level.
# Usage: ./verify.sh /path/to/video.mp4
set -uo pipefail
F="$1"
[ -f "$F" ] || { echo "MISSING: $F"; exit 1; }

echo "=== $F ==="
echo "  size: $(stat -c %s "$F") bytes"

ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate,duration \
  -of default=noprint_wrappers=1 "$F" | sed 's/^/  video./'

if ffprobe -v error -select_streams a:0 -show_entries stream=codec_name -of csv=p=0 "$F" | grep -q .; then
  ffprobe -v error -select_streams a:0 -show_entries stream=codec_name,sample_rate,channels,duration \
    -of default=noprint_wrappers=1 "$F" | sed 's/^/  audio./'
  echo "  audio.level: $(ffmpeg -v info -i "$F" -af volumedetect -f null - 2>&1 | grep -oE '(mean|max)_volume: [-0-9.]+ dB' | tr '\n' ' ')"
else
  echo "  audio: NONE"
fi

python3 - "$F" <<'PY'
import subprocess, sys, statistics, tempfile, os, re

f = sys.argv[1]

def yavg(vf):
    """Run an ffmpeg filter chain ending in signalstats and return per-frame YAVG."""
    tmp = tempfile.mktemp(suffix=".txt")
    chain = f"{vf}signalstats,metadata=print:key=lavfi.signalstats.YAVG:file={tmp}"
    subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-vf", chain, "-f", "null", "-"],
                   capture_output=True, text=True)
    vals = []
    if os.path.exists(tmp):
        vals = [float(m) for m in re.findall(r"lavfi\.signalstats\.YAVG=([0-9.]+)", open(tmp).read())]
        os.unlink(tmp)
    return vals

luma  = yavg("")
delta = yavg("tblend=all_mode=difference,")

if not luma:
    print("  VERDICT: FAIL - no frames decoded")
    sys.exit(1)

ok = True
print(f"  frames_analyzed: {len(luma)}")
print(f"  luma:   mean={statistics.mean(luma):.2f} min={min(luma):.2f} max={max(luma):.2f} "
      f"stdev_across_frames={statistics.pstdev(luma):.3f}")
print(f"  motion: mean_delta={statistics.mean(delta):.3f} max_delta={max(delta):.3f} "
      f"zero_delta_frames={sum(1 for d in delta if d < 0.01)}/{len(delta)}")

if statistics.mean(luma) < 2.0:
    print("  !! FAIL: all-black output"); ok = False
if max(delta) < 0.05:
    print("  !! FAIL: frozen, no frame-to-frame change"); ok = False
elif statistics.mean(delta) < 0.02:
    print("  !! FAIL: near-frozen"); ok = False

print("  VERDICT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
