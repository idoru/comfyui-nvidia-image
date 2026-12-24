# LongCat-Video-Avatar 1.6 — audio-driven talking video

**Files:** `build_workflow.py` (API builder; segments chained in a flat graph)
**Status:** working, measured. 1-segment and 5-segment (16.5 s) runs, plus an audio-off control and 26 s
singing runs. Not in a ComfyUI release yet: the image applies the open PR as a patch (below).
**Upstream:** [Comfy-Org/LongCat-Video-Avatar](https://huggingface.co/Comfy-Org/LongCat-Video-Avatar) (repack of
meituan-longcat/LongCat-Video-Avatar-1.6). Native nodes are in the open PR
[Comfy-Org/ComfyUI#17831](https://github.com/Comfy-Org/ComfyUI/pull/17831) (`LongCatAvatarToVideo`, `LongCatCache`,
`GetAudioDuration`).

## Running it before the PR is released

The image applies `patches/comfyui-longcat-avatar-pr17831.patch` on top of the pinned release
(`COMFYUI_PATCHES` in the Dockerfile), so both containers have the nodes. The PR is still open as of ComfyUI
0.48.0 (2026-12-09); the patch, cut against 0.45.0, applies to 0.48.0 unchanged. The patch is PR #17831 at `e245f09`
cut against v0.45.0, plus `comfy/ldm/pan2/model.py`: the PR imports four helpers from it, and that file landed
on master after 0.45.0 (#17755). A patch-check alone will not catch that missing import: the server
crash-loops on start without it.

To refresh the patch after the PR moves:

```bash
git -C ComfyUI fetch origin pull/17831/head:longcat_pr master
git -C ComfyUI checkout v0.45.0
git -C ComfyUI diff master...longcat_pr | git -C ComfyUI apply        # the PR's own changes only
git -C ComfyUI checkout master -- comfy/ldm/pan2/model.py               # helper the PR imports
git -C ComfyUI add -N . && git -C ComfyUI diff v0.45.0 -- comfy comfy_extras > patches/comfyui-longcat-avatar-pr17831.patch
```

Once the PR is in a release, bump `COMFYUI_VERSION` and drop the patch from `COMFYUI_PATCHES`; the build
fails at the patch step if a bump no longer applies, rather than shipping a broken node.

Models (`scripts/fetch_models.sh --only longcat`, ~24 GB): `longcat-avatar-1.6_int8_convrot` (16 GB), the DMD and
OPSD LoRAs (rank 128), Whisper large-v3 encoder, umT5-XXL int8_convrot. The Wan 2.1 VAE is the existing
`vae/wan_2.1_vae.safetensors`.

## Recipe (from the PR's reference workflow)

```
UNETLoader longcat-avatar-1.6_int8_convrot
  +-> LoRA dmd  1.0 -> SamplerCustom  steps 0-4 of 8, add noise   } euler, simple, cfg 1
  +-> LoRA opsd 1.0 -> SamplerCustom  steps 4-8 of 8, no noise    }
umT5 prompt + negative, Whisper(speech) -> LongCatAvatarToVideo(start_image, 576x768, 93 frames @ 25 fps)
segment k>0: previous_frames = decoded segment k-1, video_frame_offset = k*80, overlap 13 frames,
             drop the first trim_image frames, batch everything, CreateVideo(+ speech)
```

```bash
python3 build_workflow.py --image portrait.png --audio speech.wav --seconds 16 \
    --prompt "Static camera. An elderly man ... speaks with conviction ..." -o wf.json
python3 ../lib/comfy_client.py wf.json     # either lane; LANE=1 for the second
```

`--seconds` picks the segment count: frames = 93 + 80·(segments−1). The speech file is muxed as is, so cut it
to frames/25 s.

## Measured (RTX PRO 6000 Max-Q, GPU 0, 576x768)

| run | output | time | peak VRAM* |
|---|---|---|---|
| 1 segment, cold (model load) | 93 frames, 3.72 s | 74 s | 27.4 GiB |
| 1 segment, warm (audio_strength 0 control) | 93 frames, 3.72 s | 58.5 s | 27.2 GiB |
| 5 segments, warm | 413 frames, 16.52 s | 271 s (54 s/segment) | 29.5 GiB |

\* Whole card.

That is about **15x slower than realtime**. Inputs: an H3-Image render of an elderly market worker and 16.5 s of
JFK's 1962 Rice University speech (public domain, Wikimedia Commons), which has crowd noise throughout.

## Does the audio drive the face?

Mouth-region motion (mean frame difference over a fixed mouth crop) against the speech loudness envelope:

| run | mouth motion | corr. with loudness |
|---|---|---|
| audio_strength 1.0 | **7.12** | **0.45** (peak at 3 frames / 120 ms lag) |
| audio_strength 0.0 (control) | 4.15 | 0.26 |

With speech, mouth motion is 1.7x the no-audio state and follows the speech envelope. Visually, it cycles through
open, teeth, rounded and closed shapes. In the 16.5 s run:

- identity, clothing and the scene hold for all 5 segments;
- background pedestrians keep walking, and the man gestures with the knife;
- segment boundaries show only 1.1–1.6x the median frame-to-frame change, so no jumps.

Lip shapes are plausible for the audio rather than phoneme-exact. That is expected from a whisper-feature model,
and noisy crowd audio does not help.

## Notes

- The man turns from the reference still's 3/4 pose to face the camera within the first second. Prompt
  "static camera" and a frontal reference if that matters.
- `LongCatCache` (where the condition-frame cache lives, at what precision) is optional. The defaults were fine
  at 96 GB.
- Two- and three-speaker modes exist (`mode` = `two_speakers`, with masks or a left/right split). They were not
  tested here.

## Singing (YuE2 song, with and without vocal separation)

The song was made with `../yue2/build_workflow.py` (YuE2 3B int8_convrot, template recipe, ABC planning off; 75 s
rendered in about 10 s on GPU 1). The lyrics and style prompt are in `output/newmodels/longcat/inputs/`. The singer
still is a MiniMax-H3-Image render at 1536x2048, downscaled to 576x768. Window: 3.0–29.1 s of the song, which is
8 segments (653 frames), seed 3.

| run | driving audio | output audio | time | peak VRAM |
|---|---|---|---|---|
| `sing_fullmix` | unprocessed song | song | 433 s | 30.0 GiB |
| `sing_vocals` | htdemucs vocal stem | stem | 430 s | 29.6 GiB |
| `sing_vocals_remix` | (same video) | original song muxed back with ffmpeg | — | — |

**Separation:** real htdemucs (Demucs v4, `-n htdemucs --two-stems vocals`), run on CPU in a throwaway venv
(torch 2.5.1, demucs 4.0.1): 21 s for two 75 s songs. The `FL_Audio_Separation` node installed in the image is
**not** htdemucs: it is torchaudio's `HDEMUCS_HIGH_MUSDB_PLUS` (Demucs v3).

**Result:**
- Both runs sing convincingly. She stays closed or relaxed through instrumental gaps, opens wide on held notes,
  and closes her eyes on emotional lines.
- Mouth motion is 1.55x higher while she sings than in the gaps (singing frames taken from the vocal stem).
- It correlates 0.70 with the vocal envelope, best when the motion leads the voice by about 0.3 s (0.54–0.59 at
  zero offset). Part of that lead is the measurement: mouths open at phrase onsets, before a held note gets loud.
- The stem-driven video is near-identical to the full-mix one: same seed, frames 28 dB apart, same mouth shapes.
  The Whisper features already pick the voice out of YuE2's sparse mix. Expect separation to matter with dense
  arrangements or backing vocals.
