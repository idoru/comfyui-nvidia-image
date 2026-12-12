#!/usr/bin/env bash
# Generate the Instant-Shave input clip with the ratified t2v workflow, instead of
# using footage of a real person.
#
# This is the one asset here that a workflow generates rather than downloads. The
# checked-in iclora_shave_960x544.mp4 is its output at the default seed; re-running
# regenerates it (generation is not bit-exact, so expect a different clip).
#
# WHY generate rather than source footage:
#
#   Instant-Shave digitally alters a person's face, and the output is destined for
#   a commercial portfolio. A public-domain licence clears COPYRIGHT in footage; it
#   does not grant rights to the LIKENESS of the people in it. Those are separate
#   questions, and for a living, identifiable person only the first one is ever
#   cleared by a PD tag. Generating the subject means no real person is involved at
#   any point.
#
#   It is also the better demo: t2v -> IC-LoRA v2v chains two capabilities, and the
#   "before" clip is one you own outright and can publish beside the "after".
#
# The ratified t2v defaults are already exactly what Instant-Shave needs --
# 960x544 (multiple of 32, matching instant-shave's reference_downscale_factor of
# 1), 121 frames (on the 1+8k grid), 24 fps, and a real AAC audio track (the
# workflow freezes source audio, so a silent input would fail at VAEEncodeAudio).
# So there is no ffmpeg step at all: the generated file drops straight in.
#
# Usage:  ./make_shave_source.sh [seed]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WF="$HERE/.."
SEED="${1:-20260812}"
. "$HERE/../../../scripts/lane.sh"   # COMFY, HOST_OUT for $LANE
OUT_DIR="$HOST_OUT"
DEST=iclora_shave_960x544.mp4

# A fictional subject. Long and specific, the way LTX-2.5 wants: a clear full
# beard (the thing being removed), a visible jaw and mouth, enough head motion to
# prove this is video rather than a per-frame image edit, and a locked-off camera
# so nothing but the face changes. The audio is described because LTX-2.5
# generates video and sound jointly.
PROMPT="A medium close-up portrait of a man in his early forties with a full, thick, \
dark beard and short cropped hair, seated indoors against a plain warm grey wall. Soft \
window light falls from camera left, modelling his cheekbones and catching the \
individual hairs of the beard along his jawline. He looks slightly off to one side, \
then turns his head to face the lens and speaks a few unhurried words, his mouth and \
jaw clearly visible throughout. Shallow depth of field with the background gently \
defocused. The camera is locked off on a tripod and does not move. Natural skin \
texture, no makeup, documentary photography look, 50mm lens. Quiet room tone with the \
faint hum of a distant air conditioner under the soft sound of his voice."

echo "Generating the Instant-Shave source clip (seed $SEED)..."
echo "This is a real generation and will occupy the GPU for ~20 s."
( cd "$WF" && ./run.sh "$PROMPT" "$SEED" --prefix "video/iclora_shave_src_s${SEED}" )

SRC=$(ls -t "$OUT_DIR"/video/iclora_shave_src_s${SEED}_*.mp4 2>/dev/null | head -1)
[ -n "$SRC" ] || { echo "no output found under $OUT_DIR/video/" >&2; exit 1; }
echo "generated: $SRC"

# Confirm it really is on-spec before it becomes an input to anything else.
read -r W H N < <(ffprobe -v error -select_streams v:0 -count_frames \
    -show_entries stream=width,height,nb_read_frames -of csv=p=0 "$SRC" | tr ',' ' ')
A=$(ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 "$SRC" | head -1)
echo "  ${W}x${H}, ${N} frames, audio=${A:-NONE}"
[ "$W" = 960 ] && [ "$H" = 544 ] || { echo "*** unexpected resolution ***" >&2; exit 1; }
(( N % 8 == 1 )) || { echo "*** $N frames is not on the 1+8k grid ***" >&2; exit 1; }
[ -n "$A" ] || echo "*** WARNING: no audio stream; VAEEncodeAudio will fail ***"

cp "$SRC" "$HERE/$DEST"
curl -fsS -F "image=@$HERE/$DEST" -F "overwrite=true" "$COMFY/upload/image" >/dev/null
echo "-> $HERE/$DEST  (and uploaded to ComfyUI/input)"
echo
echo "Keep the generated clip as the 'before' of the before/after pair."
echo "Iterate the seed on this step until the beard is unmistakable and the framing"
echo "is a real medium close-up -- it costs ~20 s a try and it is the single biggest"
echo "determinant of whether the shave reads at all."
