#!/usr/bin/env bash
# Prepare the LTX-2.5 IC-LoRA demo inputs from their public-domain sources.
#
# Only the trimmed derivatives are committed. Full-length sources land in src/,
# which is gitignored and can be deleted after a run -- see SOURCES.md for the URL
# and the exact command needed to reproduce any of them.
#
# Every ffmpeg invocation is echoed as it runs, and SOURCES.md carries the same
# commands verbatim, so the provenance chain from URL to committed file is complete.
#
# ---------------------------------------------------------------------------
# Why the geometry is this specific -- three constraints, all verified against the
# running ComfyUI rather than assumed:
#
#   1. length % 8 == 1, cap 1000.   EmptyLTXVLatentVideo declares step=8. For the
#      video-driven workflows the length is NOT a parameter: it is read off the
#      source at runtime (GetImageSize.batch_size), so the FILE has to be on the
#      grid. Every clip here is 121 frames (5.042 s @ 24 fps).
#
#   2. Resolution must already equal the generation resolution. The graphs contain
#      a `ResizeImageMaskNode "scale shorter dimension"` and, for the ref0.5 LoRAs,
#      a `"scale to multiple"`. The latter FLOORS:
#          target = (dim // multiple) * multiple
#      so a 544-tall clip through a multiple-of-64 resize silently becomes 512 and
#      the aspect shifts. Everything here is pre-scaled so both resizes are no-ops.
#
#   3. The multiple is 32 or 64 depending on the LoRA. LTXICLoRALoaderModelOnly
#      reads `reference_downscale_factor` from the safetensors metadata and the
#      graph computes `multiple = factor * 32`. Read from the files on disk:
#          motion-track-control-ref0.5  -> 2  -> multiples of 64
#          union-control-ref0.5         -> 2  -> multiples of 64
#          ingredients-0.9              -> 1  -> multiples of 32
#          in-outpainting-0.9           -> 1  -> multiples of 32
#          instant-shave-0.9            -> 1  -> multiples of 32
#
#   Audio: v2v_shave, inpaint and outpaint FREEZE the source audio
#   (GetVideoComponents -> VAEEncodeAudio -> LTXVSetAudioRefTokens). A source with
#   no audio stream fails there, so those clips are always muxed with an audio
#   track -- real if the source had one, silent AAC if it did not. Silent-era film
#   is silent, so it gets the latter.
#
# Usage:  ./prep_assets.sh [name ...]     (no args = all)
#         KEEP_SRC=1 ./prep_assets.sh     (do not suggest deleting src/ at the end)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p src

FPS=24
FRAMES=121          # 1 + 8*15

# Echo every derivation command, so what ran and what is in SOURCES.md agree.
run() { printf '  $ %s\n' "$*"; "$@"; }

# Wikimedia asks for a descriptive User-Agent; set ASSET_FETCH_UA to add your own contact.
UA="${ASSET_FETCH_UA:-comfyui-nvidia-image asset prep/1.0 (+https://github.com/idoru/comfyui-nvidia-image)}"

fetch() {  # fetch <url> <dest>  -- stills only; videos are stream-trimmed
  [ -s "src/$2" ] && { echo "  have src/$2"; return; }
  echo "  GET $1"
  # upload.wikimedia.org rate-limits aggressively; a descriptive User-Agent and a
  # pause between requests are both needed to avoid 429s.
  curl -fL --retry 5 --retry-delay 5 --progress-bar -A "$UA" -o "src/$2" "$1"
  sleep 3
}

# clip <url> <dest> <seek> <WxH> <keep|silent>
#
# Downloads to src/ (gitignored) and trims locally. Streaming the trim straight
# off the URL also works and is tempting, but upload.wikimedia.org rate-limits and
# a truncated stream surfaces as a *misleading* "No space left on device" from the
# audio filter -- the null source keeps producing audio forever after the video
# input dies, and the muxer queue overflows. Downloading first fails honestly.
# Every source here is under ~80 MB, and none of it is committed.
#
# `-frames:v $FRAMES` makes the 1+8k grid true by construction rather than by luck,
# and the scale/crop pair pins the exact generation resolution so the graph's own
# resize nodes are no-ops (they FLOOR to the multiple and would shift the aspect).
clip() {
  local u=$1 d=$2 ss=$3 wh=$4 aud=$5 n=${6:-$FRAMES} w h vf
  fetch "$u" "$(basename "$d" .mp4).src"
  local src="src/$(basename "$d" .mp4).src"
  w=${wh%x*}; h=${wh#*x}
  vf="fps=${FPS},scale=${w}:${h}:force_original_aspect_ratio=increase:flags=lanczos,crop=${w}:${h}"
  if [ "$aud" = silent ]; then
    run ffmpeg -nostdin -y -loglevel error \
      -ss "$ss" -i "$src" \
      -f lavfi -i anullsrc=channel_layout=stereo:sample_rate=48000 \
      -vf "$vf" -frames:v "$n" -map 0:v:0 -map 1:a:0 -shortest \
      -c:v libx264 -preset slow -crf 19 -pix_fmt yuv420p -c:a aac -b:a 96k "$d"
  else
    run ffmpeg -nostdin -y -loglevel error \
      -ss "$ss" -i "$src" \
      -vf "$vf" -frames:v "$n" -af "aresample=48000,apad" \
      -c:v libx264 -preset slow -crf 19 -pix_fmt yuv420p -c:a aac -b:a 96k -shortest "$d"
  fi
}

# still <src> <dest> <WxH> [seek] [pre_crop]
#   pre_crop is an ffmpeg crop=W:H:X:Y applied BEFORE scaling, to strip letterbox
#   or pillarbox bars. This matters more than it sounds: the generation resolution
#   is taken from GetImageSize of this very image, so a black bar left in here
#   becomes a black bar baked into every frame of the output.
still() {
  local s=$1 d=$2 wh=$3 ss=${4:-0} pre=${5:-} w h vf
  w=${wh%x*}; h=${wh#*x}
  vf=""
  [ -n "$pre" ] && vf="${pre},"
  vf="${vf}scale=${w}:${h}:force_original_aspect_ratio=increase:flags=lanczos,crop=${w}:${h}"
  run ffmpeg -nostdin -y -loglevel error -ss "$ss" -i "src/$s" -vf "$vf" -frames:v 1 "$d"
}

# White = regenerate, black = keep. Drawn procedurally so it is reproducible and
# adds no binary asset. $MASK_BOX (from sources.conf) is a drawbox expression, so
# the mask can follow the subject using ffmpeg's per-frame `n`/`t` variables.
make_mask() {
  local out=$1 w=$2 h=$3
  run ffmpeg -nostdin -y -loglevel error \
    -f lavfi -i "color=c=black:s=${w}x${h}:r=${FPS}" -frames:v "$FRAMES" \
    -vf "drawbox=${MASK_BOX}:color=white@1.0:t=fill,format=gray,format=yuv420p" \
    -c:v libx264 -preset slow -crf 12 -pix_fmt yuv420p "$out"
}

# Three subjects on ONE 16:9 canvas, each in a known third, so the prompt can refer
# to them by position. The sheet's aspect ratio becomes the VIDEO's aspect ratio
# (EmptyLTXVLatentVideo takes its size from GetImageSize of the resized sheet), so
# this must not be a long contact strip.
# $CROP_SHEET_A/B/C are optional ffmpeg crop= filters applied to each panel BEFORE
# scaling -- used here to cut a printed caption off one of the plates. Text inside
# an IC-LoRA guide tends to come back as garbled lettering in the output, so any
# legible caption is worth removing.
make_sheet() {
  local out=$1 w=$2 h=$3 cw=$(( $2 / 3 ))
  local ca=${CROP_SHEET_A:+${CROP_SHEET_A},}
  local cb=${CROP_SHEET_B:+${CROP_SHEET_B},}
  local cc=${CROP_SHEET_C:+${CROP_SHEET_C},}
  run ffmpeg -nostdin -y -loglevel error \
    -i src/sheet_a.src -i src/sheet_b.src -i src/sheet_c.src \
    -filter_complex "\
[0:v]${ca}scale=${cw}:${h}:force_original_aspect_ratio=increase:flags=lanczos,crop=${cw}:${h}[a];\
[1:v]${cb}scale=${cw}:${h}:force_original_aspect_ratio=increase:flags=lanczos,crop=${cw}:${h}[b];\
[2:v]${cc}scale=${cw}:${h}:force_original_aspect_ratio=increase:flags=lanczos,crop=${cw}:${h}[c];\
[a][b][c]hstack=inputs=3,scale=${w}:${h}[out]" \
    -map "[out]" -frames:v 1 "$out"
}

check() {  # check <file> [expected_frames]
  local f=$1 want=${2:-$FRAMES} n w h fps a sz
  n=$(ffprobe -v error -select_streams v:0 -count_frames \
        -show_entries stream=nb_read_frames -of csv=p=0 "$f")
  read -r w h fps < <(ffprobe -v error -select_streams v:0 \
        -show_entries stream=width,height,r_frame_rate -of csv=p=0 "$f" | tr ',' ' ')
  a=$(ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 "$f" | head -1)
  sz=$(du -h "$f" | cut -f1)
  printf '  -> %-36s %sx%s %s frames @ %s audio=%-5s %s' \
         "$(basename "$f")" "$w" "$h" "$n" "$fps" "${a:-NONE}" "$sz"
  [ "$n" = "$want" ] || printf '  *** %s FRAMES, WANT %s ***' "$n" "$want"
  (( n % 8 == 1 ))   || printf '  *** NOT ON THE 1+8k GRID ***'
  (( w % 32 == 0 && h % 32 == 0 )) || printf '  *** NOT A MULTIPLE OF 32 ***'
  echo
}

check_still() {
  local f=$1 w h
  read -r w h < <(ffprobe -v error -select_streams v:0 -show_entries stream=width,height \
                    -of csv=p=0 "$f" | tr ',' ' ')
  printf '  -> %-36s %sx%s %s\n' "$(basename "$f")" "$w" "$h" "$(du -h "$f" | cut -f1)"
}

# ---------------------------------------------------------------------------
# Source URLs, seek offsets and mask geometry. See SOURCES.md for the licence and
# provenance of every one.
# ---------------------------------------------------------------------------
# shellcheck disable=SC1091
source ./sources.conf

run_one() {
  case $1 in

    shave)  # V2V Instant-Shave -- SECONDARY source only. The primary is generated:
            # see ./make_shave_source.sh and SOURCES.md "Likeness".
      clip "$URL_SHAVE" "iclora_shave_${WH_SHAVE}.mp4" "$SS_SHAVE" "$WH_SHAVE" \
           silent "$FRAMES_SHAVE"
      check "iclora_shave_${WH_SHAVE}.mp4" "$FRAMES_SHAVE" ;;

    union)  # Union-Control depth reference. ref0.5 -> multiples of 64;
            # 768x576 = 12x9, which is this film's native size, so nothing is
            # rescaled or cropped.
      clip "$URL_UNION" "iclora_union_${WH_UNION}.mp4" "$SS_UNION" "$WH_UNION" silent
      check "iclora_union_${WH_UNION}.mp4" ;;

    union_pose)  # Union-Control pose variant: a near-matte single figure.
      clip "$URL_UNION_POSE" "iclora_union_pose_${WH_UNION_POSE}.mp4" \
           "$SS_UNION_POSE" "$WH_UNION_POSE" silent
      check "iclora_union_pose_${WH_UNION_POSE}.mp4" ;;

    inpaint)  # Inpaint source + its generated mask. 1024x576 keeps the graph's
              # scale-to-multiple-64 a no-op too.
      clip "$URL_INPAINT" "iclora_inpaint_${WH_INPAINT}.mp4" "$SS_INPAINT" \
           "$WH_INPAINT" "$AUD_INPAINT"
      check "iclora_inpaint_${WH_INPAINT}.mp4"
      make_mask "iclora_inpaint_mask_${WH_INPAINT}.mp4" "${WH_INPAINT%x*}" "${WH_INPAINT#*x}"
      check "iclora_inpaint_mask_${WH_INPAINT}.mp4" ;;

    outpaint)  # Outpaint source: true 9:16, to be widened. 576x1024 = 9x16 of 64.
      clip "$URL_OUTPAINT" "iclora_outpaint_${WH_OUTPAINT}.mp4" "$SS_OUTPAINT" \
           "$WH_OUTPAINT" "$AUD_OUTPAINT"
      check "iclora_outpaint_${WH_OUTPAINT}.mp4" ;;

    track)  # Motion-track still. ref0.5 -> multiples of 64; 1024x576.
      fetch "$URL_TRACK" track.src
      still track.src iclora_track_1024x576.png 1024x576 "${SS_TRACK:-0}" "${CROP_TRACK:-}"
      check_still iclora_track_1024x576.png ;;

    sheet)  # Ingredients reference sheet, built 16:9 -- see make_sheet.
      fetch "$URL_SHEET_A" sheet_a.src
      fetch "$URL_SHEET_B" sheet_b.src
      fetch "$URL_SHEET_C" sheet_c.src
      make_sheet iclora_sheet_960x544.png 960 544
      check_still iclora_sheet_960x544.png ;;

    *) echo "unknown target: $1" >&2; return 1 ;;
  esac
}

for t in ${*:-shave union union_pose inpaint outpaint track sheet}; do echo "== $t"; run_one "$t"; done

echo
echo "committed derivatives:"; du -ch iclora_* 2>/dev/null | tail -1
[ -n "${KEEP_SRC:-}" ] || { echo "src/ (not committed): $(du -sh src 2>/dev/null | cut -f1) -- safe to delete"; }
echo
echo "Next: ./upload_assets.sh   (LoadVideo/LoadImage are COMBO inputs over"
echo "ComfyUI/input, so the workflows will not validate until the files are there)"
