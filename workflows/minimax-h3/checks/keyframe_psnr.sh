#!/usr/bin/env bash
# i2v control-efficacy check: how close is the clip's first (or last) frame to the
# still it was supposedly conditioned on?
#
#   ./keyframe_psnr.sh <video.mp4> <still.png> [first|last]
#
# Prints Y/U/V/average PSNR in dB. Run it on the i2v clip AND on a t2v clip made from
# the same prompt and seed: the number only means something as a difference.
# "It looks like the picture" is what a prompt alone can also achieve.
#
# The still is scaled to the video's geometry first. Note that the node itself scales
# first_frame with crop="disabled" (a plain stretch) but last_frame with crop="center"
# (aspect-preserving cover-crop), so for a last_frame whose aspect differs from the
# canvas this check compares against the stretch and will read low for that reason
# alone. Keep the asset on the generation aspect and the two agree.
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: $0 <video.mp4> <still.png> [first|last]"; exit 2; }
V="$1"; S="$2"; WHICH="${3:-first}"

WH=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height \
             -of csv=p=0 "$V")
W="${WH%,*}"; H="${WH#*,}"

case "$WHICH" in
  first) SEL="select=eq(n\,0)";;
  last)  SEL="reverse,select=eq(n\,0)";;
  *)     echo "third argument must be 'first' or 'last'"; exit 2;;
esac

# -v info, not -v error: the psnr filter reports its summary at info level.
ffmpeg -v info -nostats -i "$V" -i "$S" -lavfi \
  "[0:v]${SEL},setpts=N/TB[a];[1:v]scale=${W}:${H}:flags=lanczos,format=yuv420p[b];[a][b]psnr" \
  -f null - 2>&1 | sed -n "s/.*PSNR /  ${WHICH} frame PSNR /p"
