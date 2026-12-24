# MiniMax H3 — image to video (with audio)

**File:** `minimax_h3_i2v.json` (API format, 15 nodes)
**Status:** ratified — 5 headless runs, 0 failures, every output verified with `ffprobe`, and
the conditioning **measured** against a t2v control. The checked-in snapshot was submitted
directly to `/prompt` as a final check and reproduced the ratified 33.86 dB exactly.
**Derived from:** the `video_minimax_h3_i2v` template shipped in `comfyui_workflow_templates`.

Same graph and same checkpoint as [t2v](minimax_h3_t2v.md), plus a `LoadImage` wired into
`MiniMaxH3ImageToVideo.first_frame`. That input is *optional on the same node* — the t2v
workflow is this graph with the image detached — so everything in the t2v doc applies here
unchanged.

`last_frame` is the mirror input: supply it instead and the clip **arrives** at your still.

---

## The conditioning is real, and was measured

`verify.sh` cannot tell an anchored clip from a clip that merely matches the prompt, so the
number that matters is a difference against a t2v run of the **same prompt at the same seed**:

| clip | frame-0 PSNR vs the input still |
|---|---|
| i2v, seed 202601 | **33.86 dB** |
| i2v, seed 202602 | **33.94 dB** |
| i2v, seed 202603 | **33.88 dB** |
| t2v, same prompt, same seed, no image | **11.03 dB** |

A **22.8 dB gap**, and the anchored value is flat across seeds to within 0.08 dB — the
keyframe latent is re-injected every step and the seed simply does not move it. (For scale:
the comparable LTX-2.5 i2v measurement is a 16 dB gap.)

The clips still diverge downstream — whole-clip PSNR between the three seeds is 24.4 and
25.3 dB — so the still fixes the opening, not the take.

```bash
./checks/keyframe_psnr.sh <video.mp4> <still.png> [first|last]
```

### `last_frame` was measured the same way

Seed 202604, `--last-frame` only, prompt describing a clearing overcast:

| | PSNR vs the still |
|---|---|
| **last** frame of the `--last-frame` clip | **34.00 dB** |
| **last** frame of an ordinary i2v clip (only `first_frame` anchored) | 20.63 dB |
| **first** frame of the `--last-frame` clip | 11.38 dB |

It opens on unrelated cloud, clears, and lands on the photograph. Both keyframe inputs work,
independently, and the unanchored end is genuinely free.

---

## Requirements

Identical to [t2v](minimax_h3_t2v.md#requirements) — **no extra models**, same
`minimax_h3_fl2va_*` checkpoint. (r2v is the one that needs a different checkpoint.)

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
./run.sh "your prompt" 202601 \
    --mode i2v --first-frame assets/h3_i2v_sarychev_704x576.png \
    --width 704 --height 576
./verify.sh ../../output/video/H3_s202601_00001_.mp4
```

`--first-frame`, `--last-frame` (and the r2v reference flags) take **any local path** and
`run.sh` uploads it for you. This matters: `ComfyUI/input/` lives in the container's writable
layer and is wiped by a container recreate, so the auto-upload makes the recipe self-healing.

Submitting the checked-in JSON directly requires the image to already be in `ComfyUI/input/`
under the name its `LoadImage` node references — run `assets/upload_assets.sh` first, or just
use `run.sh`.

### Measured cost

| config | wall-clock | peak VRAM |
|---|---|---|
| 704x576, 124f, 20 steps | **69–70 s** | ~42.5 GiB |

Indistinguishable from t2v at the same pixel count — one VAE encode of one still is nothing.
The first run of a session reads 89 s and a much larger VRAM figure only because it is paying
for the checkpoint load and eviction of whatever was resident.

---

## The one thing that will bite you: the first frame is *stretched*

`MiniMaxH3ImageToVideo` resizes `first_frame` with `crop="disabled"` — **a plain stretch** to
`width` x `height`, no letterbox, no crop. Hand it a 16:9 still on a 4:3 canvas and it will
squash, silently, and the whole clip inherits the distortion.

`last_frame` does **not** behave the same way: it is resized with `crop="center"`, an
aspect-preserving cover-crop. The asymmetry is deliberate in the node — the first frame is the
geometry anchor, the last frame follows it — but it means the two inputs want their assets
prepared differently, and only one of them forgives a mismatch.

**So: crop the still to the generation aspect yourself.** `assets/prep_assets.sh` does exactly
that, which is why `h3_i2v_sarychev_704x576.png` has the geometry it has.

Picking a canvas for an existing still, in order of preference:

1. Choose `width`/`height` on the 32-grid closest to the still's native aspect (704x576 for a
   5:4 photograph, 864x480 for 16:9). The template ships a `ResolutionSelector` +
   `GetImageSize` pair to help with this in the UI; headlessly it is arithmetic.
2. Failing that, centre-crop the still to the canvas aspect before feeding it in.
3. Never just scale it.

---

## Tuning knobs

Everything in the [t2v knob table](minimax_h3_t2v.md#tuning-knobs) applies. i2v-specific:

| knob | flag | node | default | notes |
|---|---|---|---|---|
| **first frame** | `--first-frame` | `200` `image` | — | Any local path; uploaded automatically. **Stretched** to the canvas — see above. Only the first image of a batch is used. |
| **last frame** | `--last-frame` | `201` `image` | — | Same, but cover-cropped, and pinned to frame `length - 1`. Usable alone or with `--first-frame`. |
| `width`/`height` | `--width`/`--height` | `104` | 704x576 here | The ratified geometry matches the shipped asset. The t2v ladder and the 1344x768 native cap are unchanged. |

Node ids are for editing the checked-in JSON directly; the prompt, seed and output name live where
they do in t2v (`104`, `15`, `92`). See
[Submitting without the helper scripts](../README.md#submitting-without-the-helper-scripts).

**Seed still matters, but less.** It no longer controls the opening composition — that is the
image's job now — so it is buying you motion and everything after frame 0. Sample it anyway;
the t2v doc's finding that seed beats wording is not repealed, only narrowed.

### Not verified here

`--first-frame` **and** `--last-frame` together (each was ratified alone), batches of more than
one image, and stills whose aspect differs from the canvas — the last of these is *known* to
distort and was deliberately not made to look acceptable.

---

## Prompting

Follow the [t2v prompting section](minimax_h3_t2v.md#prompting) — the look paragraph, the
single take, the explicit `Audio:` line. One i2v-specific adjustment:

**Describe the motion, not the scene.** The scene is already fixed by the image, and prompt
text that re-describes it competes with the anchor rather than reinforcing it. The ratified
prompt spends its words on what should *change* — "the ash column boils steadily upward", "the
pileus cap swells and thins", "the camera does not move" — and that is what the clip delivers.

The t2v failure mode of multi-beat storyboards re-staging the scene applies here with extra
force: the model has been handed a scene it must honour at frame 0, so a storyboard that
teleports elsewhere puts the two conditions in direct conflict.

---

## Known-unverified

**Audio quality has never been assessed.** Objective facts only: AAC stereo, 32 kHz, non-silent
(mean −14.0 dB, max −5.7 dB on seed 202601), no clipping. Nobody has listened to it.

The i2v clips also read as **low-motion** — mean frame-delta 0.48–0.66 against 1.14 for the
t2v control on the same prompt. That is one prompt on one subject, not a general law, but it
is consistent with the anchor damping motion, and it is the direction the t2v doc already
warns about: if you care about motion, measure it.
