#!/usr/bin/env bash
# Rebuild every committed input in this directory from its public-domain source.
#
#   ./prep_assets.sh            # all of them
#   ./prep_assets.sh i2v        # or just some: i2v | r2v
#
# Sources land in src/ (gitignored, deletable); only the small derivatives here are
# committed. Every command is echoed as it runs, so the chain source -> committed
# file is reproducible and auditable. Licences are in SOURCES.md.
set -euo pipefail
cd "$(dirname "$0")"
. ./sources.conf

UA="${ASSET_FETCH_UA:-comfyui-nvidia-image asset prep/1.0 (+https://github.com/idoru/comfyui-nvidia-image)}"
mkdir -p src

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
run() { printf '  $ %s\n' "$*"; eval "$@"; }

fetch() {  # fetch <url> <dest>
  if [ -s "$2" ]; then echo "  (cached) $2"; return; fi
  run curl -sL --max-time 600 -A "'$UA'" -o "'$2'" "'$1'"
}

# crop_scale <src> <dst> <W> <H>
# Centre-crop <src> to exactly W:H, then scale to WxH. Two steps, not one, because
# a bare scale would change the aspect ratio and both H3 conditioners feed their
# inputs to the model without letterboxing.
crop_scale() {
  local s="$1" d="$2" w="$3" h="$4"
  run ffmpeg -y -v error -i "'$s'" \
      -vf "\"crop='min(iw,ih*$w/$h)':'min(ih,iw*$h/$w)',scale=$w:$h:flags=lanczos\"" \
      -frames:v 1 "'$d'"
  printf '  -> %s (%s)\n' "$d" "$(ffprobe -v error -select_streams v:0 \
      -show_entries stream=width,height -of csv=p=0:s=x "$d")"
}

SEL="${1:-all}"

if [ "$SEL" = all ] || [ "$SEL" = i2v ]; then
  say "i2v first frame -- Sarychev Peak eruption (NASA, PD-USGov)"
  fetch "$URL_I2V" src/sarychev.jpg
  crop_scale src/sarychev.jpg "h3_i2v_sarychev_${WH_I2V}.png" "${WH_I2V%x*}" "${WH_I2V#*x}"
fi

if [ "$SEL" = all ] || [ "$SEL" = r2v ]; then
  say "r2v <Picture 1> -- van Gogh, Sunflowers 1888 (PD)"
  fetch "$URL_R2V_1" src/sunflowers.jpg
  crop_scale src/sunflowers.jpg "h3_r2v_sunflowers_${WH_R2V_1}.png" "${WH_R2V_1%x*}" "${WH_R2V_1#*x}"

  say "r2v <Picture 2> -- Aivazovsky, The Ninth Wave 1850 (PD)"
  fetch "$URL_R2V_2" src/ninthwave.jpg
  crop_scale src/ninthwave.jpg "h3_r2v_ninthwave_${WH_R2V_2}.png" "${WH_R2V_2%x*}" "${WH_R2V_2#*x}"
fi

say "committed inputs"
ls -la h3_*.png
