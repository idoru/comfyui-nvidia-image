# MiniMax H3 — reference to video (with audio)

**File:** `minimax_h3_r2v.json` (API format, 16 nodes)
**Status:** ratified — 9 headless runs, 0 failures, every output verified with `ffprobe`, and
the reference conditioning **measured with an ablation**, not assumed. The checked-in snapshot was
submitted directly to `/prompt` as a final check and reproduced the ratified 0.199 exactly.
**Derived from:** the `video_minimax_h3_r2v` template shipped in `comfyui_workflow_templates`.

Give H3 up to nine images, three videos and three audio clips as *references*, and refer to
them in the prompt as `<Picture i>`, `<Video k>` and `<Audio j>`. The model composes a new shot
out of them. It is a different capability from i2v: i2v pins frame 0 to a picture, r2v carries
the **subject** of a picture into a scene it invents.

---

## It is a different checkpoint

| | t2v / i2v | **r2v** |
|---|---|---|
| UNET | `minimax_h3_fl2va_pruned_int8_convrot` | **`minimax_h3_ref2va_pruned_int8_convrot`** |
| conditioner | `MiniMaxH3ImageToVideo` | **`MiniMaxH3ReferenceToVideo`** |
| VAEs | video | video **and audio** — it encodes reference audio |

`fl2va` = first/last → video+audio; `ref2va` = reference → video+audio. Same size (20.97 GB),
same everything else, and **they do not co-reside** — alternating r2v and i2v runs pays a
checkpoint reload each time. Batch your runs by mode.

Every `*_bf16` / `*_pruned_bf16` / `*_pruned_fp8_scaled` variant of `ref2va` is on disk too,
and all are untested here, exactly as for `fl2va`.

---

## The references were measured, by ablation

The ratified prompt **never names a colour, a flower, a vase, a sea or a painting.** It says
only "the object from `<Picture 1>` ... in the place shown in `<Picture 2>`". That is the whole
design: a prompt that cannot produce the result on its own, so anything that arrives must have
come through the references.

Four runs at **identical prompt and identical seed (303001)**, differing only in what was
attached:

| references attached | what came out |
|---|---|
| none | a pale van parked on a beach |
| `<Picture 1>` only (sunflowers) | the van Gogh vase of sunflowers, on a flat grey plain — **no sea** |
| `<Picture 2>` only (the seascape) | a sailing ship on open water — **no sunflowers** |
| **both** | **the vase of sunflowers riding a green swell** |

Each reference contributes something the others cannot, and the no-reference baseline contains
neither. That is attribution, not resemblance.

The colour instrument agrees on `<Picture 1>` — cosine similarity of the output's RGB histogram
to the reference:

```bash
./checks/palette_match.py assets/h3_r2v_sunflowers_576x736.png <video.mp4> [<video.mp4> ...]
```

| run (seed 303001) | similarity to `<Picture 1>` |
|---|---|
| both references | **0.199** |
| `<Picture 1>` only | 0.123 |
| no references | 0.032 |
| `<Picture 2>` only | 0.023 |

A **6x** separation between "sunflowers attached" and "not attached", in a prompt that never
says yellow.

### Where that instrument fails, stated plainly

**The same check is blind to `<Picture 2>`**: 0.091 with the seascape attached against 0.095
with nothing attached — if anything, backwards. The seascape's contribution was *subject
matter* (a sea, and in the solo run its ship), while its palette — a dark amber storm sky — did
not transfer at all; the generated sea is bright teal under white cumulus. A colour histogram
cannot see any of that.

So the palette check is a **one-sided instrument**: a high score is evidence of transfer, a low
score is not evidence of its absence. The ablation is what actually carries the claim, and it
is what to repeat if you retarget this workflow.

---

## Seed decides whether it composes or just copies

The single most important behaviour here, and the reason three seeds were run:

| seed | similarity to `<Picture 1>` | what it did |
|---|---|---|
| **303001** | 0.199 | composed both references — sunflowers on the sea |
| 303002 | 0.710 | **replayed the painting**: the vase, the yellow wall, the blue table-line, faintly animated. `<Picture 2>` ignored entirely |
| 303003 | 0.716 | the same |

Two of three seeds collapsed into near-reproduction of `<Picture 1>` and dropped the second
reference on the floor. Both still pass every mechanical check — correct frame count, real
audio, not black, not frozen — and both are near-still (mean frame-delta 1.5–2.1 against 2.6
for the composing seed).

**A high palette score is therefore not "better".** It is exactly what copying looks like. The
metric measures *transfer*, and total transfer is failure. Read the number together with a
frame strip; never alone.

Practically: **sample several seeds and look at them.** This is the t2v doc's "seed beats
wording" finding in its sharpest form — here the seed decides not how the shot looks but
whether the workflow does its job at all.

---

## Requirements

As [t2v](minimax_h3_t2v.md#requirements), except the UNET:

| file | category |
|---|---|
| **`minimax_h3_ref2va_pruned_int8_convrot.safetensors`** | `diffusion_models` |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `text_encoders` |
| `minimax_h3_video_vae_fp16.safetensors` | `vae` |
| `minimax_h3_audio_vae_fp32.safetensors` | `vae` |

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
./run.sh "One continuous take: the object from <Picture 1> in the place shown in <Picture 2>. \
Audio: the ambient sound of that place." 303001 --mode r2v \
    --ref-image assets/h3_r2v_sunflowers_576x736.png \
    --ref-image assets/h3_r2v_ninthwave_800x512.png
./verify.sh ../../output/video/H3_s303001_00001_.mp4
```

`--ref-image` is repeatable and takes **any local path**; `run.sh` uploads each one, so the
recipe survives a container recreate. `--ref-video` and `--ref-audio` work the same way.

To submit the checked-in JSON directly, run `assets/upload_assets.sh` first.

### Measured cost

| config | wall-clock | peak VRAM |
|---|---|---|
| 864x480, 124f, 20 steps, 2 reference images | **76–85 s** | ~42.6 GiB |
| the same with no references | 66 s | ~42.5 GiB |

Reference tokens ride through every sampling step, so they cost time on every step — about
10 s here for two images. Nine would not be free.

---

## `<Picture i>` numbering is positional, and it renumbers

Ordinals are **1-based, per type, in connection order** — not slot number, not the order you
happened to type the flags into some other tool. The node presents images first, then videos
(each soundtrack's `<Audio j>` immediately before its `<Video k>`), then standalone audio.

**Detaching a reference renumbers everything after it.** The `<Picture 2>`-only ablation above
is the demonstration: with the sunflowers removed, the seascape became `<Picture 1>`, so a
prompt asking for "the object from `<Picture 1>`" asked for the object in the *seascape* — and
got a ship. The graph does not complain. Nothing errors. The prompt just quietly means
something else.

If you edit the reference list, re-read the prompt.

---

## Tuning knobs

Everything in the [t2v knob table](minimax_h3_t2v.md#tuning-knobs) applies. r2v-specific:

| knob | flag | node | default | notes |
|---|---|---|---|---|
| **references** | `--ref-image` | `210`, `211`, … | — | Repeatable, max 9. Becomes `<Picture 1..9>` in connection order. |
| **`seed`** | — | `15` | — | See above: it decides compose-vs-copy. The highest-impact knob in this workflow. |
| `--ref-video` | — | — | — | Repeatable, max 3 → `<Video 1..3>`. Needs ≥5 frames; truncated to the 17k+5 grid and to the output length. **Wired, untested.** |
| `--ref-video-audio` | — | — | off | Feeds each reference video's own soundtrack as its `<Audio j>`. **Wired, untested.** |
| `--ref-audio` | — | — | — | Repeatable, max 3 → `<Audio 1..3>`. **Wired, untested.** |
| `ref_image_size` | `--ref-image-size` | `104` | `match` | See below. |

### Editing the reference list in the JSON directly

Adding or removing a reference is **not** just adding or removing a `LoadImage` node. The
conditioner addresses its slots by dotted autogrow key, and those keys are what fix the ordinals:

```json
"104": { "class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
    "ref_images.ref_image_0": ["210", 0],
    "ref_images.ref_image_1": ["211", 0] } }
```

`ref_image_0` is `<Picture 1>`. Delete slot 0 and leave slot 1 in place and you have **not** kept
`<Picture 2>`: the node iterates the slots it was *given*, so the survivor is promoted to
`<Picture 1>` and your prompt silently starts describing it. **Measured** — a graph carrying only
`ref_images.ref_image_1` produced the same shot as one carrying only `ref_images.ref_image_0`
(palette 0.0766 against 0.0767, visually identical), not a shot with an empty first reference.

The slot *number* carries no meaning. Renumber the keys to match your intent, and re-read the
prompt. `build_workflow.py --ref-image ... --ref-image ...` does this correctly; prefer
regenerating over hand-editing.

### `ref_image_size=max` is a no-op on the prepared assets

`match` scales each reference **down only** to the generation's pixel area; `max` scales it
**down only** to a 2048 px short edge. The node never upscales. The committed assets have
576 px and 512 px short edges, so under `max` both hit `scale = min(1, 2048/576) = 1` and
nothing happens — measured: 76 s either way, and the two clips are the same shot (43 dB PSNR
apart, i.e. sampler noise).

The tooltip's warning that `max` "can be several times slower" is about **large** references.
To actually exercise it, feed the full-resolution source from `assets/src/` rather than the
prepared derivative. That path is **untested here.**

The corollary is worth stating: pre-sizing an asset for `match` **disables** `max`.

---

## Prompting

The [t2v prompting rules](minimax_h3_t2v.md#prompting) hold — look paragraph, one framing, one
take, an explicit `Audio:` line. On top of them:

1. **Use the tags.** `<Picture 1>` is what binds the reference into the text. A reference
   attached but never mentioned is a large, expensive hint with no anchor in the prompt.
2. **Say what to take from each.** "The object from `<Picture 1>`" and "the place shown in
   `<Picture 2>`" gave clean role separation. Naming a picture without saying what you want
   from it is where composition degenerates into copying.
3. **Do not re-describe the reference.** If you find yourself writing "the yellow sunflowers
   from `<Picture 1>`", you have given the model a text path to the same answer — and you have
   destroyed your own ability to tell whether the reference did anything.
4. **The template's own example is a multi-cut storyboard with a whip pan.** The t2v doc's
   first failure mode — multi-beat storyboards re-staging the scene — was never repealed, and
   with references in play there is more to re-stage. The ratified prompt here is one locked-off
   take.

---

## Known-unverified

- **Audio quality has never been assessed.** AAC stereo, 32 kHz, non-silent, no clipping. That
  is the whole of what is known.
- `--ref-video`, `--ref-video-audio`, `--ref-audio`: wired and parameter-faithful, never run.
  Reference **video** in particular has its own geometry path (`adapt_canvas`, a 768 px short
  edge with a 768x1344 area cap) that images do not go through.
- More than two reference images.
- `ref_image_size=max` against a reference large enough for it to do anything.
- Every knob the t2v doc lists as unverified — `cfg` has no meaning here either, since this
  graph also uses `BasicGuider` and so **has no negative prompt**.
