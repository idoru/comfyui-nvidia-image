# LTX-2.5 IC-LoRA — Outpaint (extend the canvas)

**File:** `ltx25_iclora_outpaint.json` (API format, 49 nodes, two stages)
**Status:** ratified — 3 consecutive successes at 3 seeds, 0 failures. **One known artefact:
a green cast over the synthesised region that no seed removed** — see below.
**Derived from:** `LTX-2.5_ICLoRA_Outpaint_Two_Stage_Distilled.json`, flattened by `flatten.py`.

Widens (or heightens) a clip beyond its original frame. The mask is **generated**, not supplied:
`ImagePadForOutpaintTargetSize` centres the source in the target and marks the new region. Each of
the two stages decodes and **Laplacian-pyramid blends** its result back onto the original, so the
original pixels are largely preserved and only the new margin is invented. Stage 1 runs at half the
padded size, stage 2 at full.

Structurally this is the most *contained* of the six: a bad generation degrades the new thirds and
cannot wreck the source.

---

## Requirements

Everything in [`ltx25_t2v_single_stage.md`](ltx25_t2v_single_stage.md#requirements), plus:

| file | category |
|---|---|
| `ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors` | `loras` (shared with [Inpaint](ltx25_iclora_inpaint.md)) |
| `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | `latent_upscale_models` |

**The source video must carry an audio stream.** This workflow *freezes* the source audio
(`GetVideoComponents → VAEEncodeAudio → LTXVSetAudioRefTokens`) rather than generating it, and a
source with no audio stream fails at `VAEEncodeAudio`. A **silent AAC track is accepted** — that
was an open question and it is now settled: the prepared asset carries silent AAC muxed by
`anullsrc` and all three runs completed. The consequence is that **the output is silent too**
(measured −91.0 dB); frozen audio means frozen, including frozen silence. `--no-audio-ref` splices
the freeze out if you would rather have no audio branch at all.

`reference_downscale_factor` is **1** for this LoRA, so the grid is 32 — but the graph also
contains a multiple-of-64 resize, so treat 64 as the requirement. Source prepared at 576x768,
padded to 1344x768 (384 px added each side, symmetric, a 2.33x widening). 121 frames.

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
cd workflows/ltx-2.5
./run_outpaint.sh "Black and white archival film from 1906 of a wide city street filmed from the \
front of a moving streetcar. Horse carts, early automobiles and pedestrians cross in front of the \
camera. Tall stone buildings with shopfronts and awnings line both sides of the street. Ambient \
street noise." 7106
./verify.sh ../../output/video/LTX25_outpaint_s7106_00001_.mp4
```

The pad node only *downscales* when the target is smaller in some dimension; at 576x768 → 1344x768
`scaling_factor = min(1344/576, 768/768) = 1.0`, so the source is padded, not resized.

### Measured cost

| | wall-clock | peak VRAM | min host RAM free |
|---|---|---|---|
| **576x768 → 1344x768, 121 frames** | **46–80 s** | 75.8 GiB | **924 MiB** |

The 924 MiB is the lowest host RAM seen anywhere in this ratification. 49 nodes across two stages
with two full-resolution decode-and-blend passes is the heaviest host-side graph of the six. It
never OOMed across three runs, but **run it alone**.

---

## Control efficacy — the evidence

This is the only one of the six with **ground truth**: the source is a portrait slice cut from the
middle of a wider 1906 street scene, so what the model has to invent is something that actually
existed and can be recovered from the original scan.

Ground truth was rebuilt with the same `-ss`/`fps` as `assets/prep_assets.sh`, scaled to the same
factor and padded to 1344x768 so it shares a coordinate system with the output. Alignment check:
the ground-truth centre against the input asset scores **r = +1.000, 51.6 dB** — the frames line
up. The source is only 970 px wide, so ground truth covers 229 of the 384 invented pixels on each
side; the outer 154 px have no reference.

| region | seed 7106 | seed 7116 | seed 7126 |
|---|---|---|---|
| **left margin, invented, vs ground truth** | **r=+0.707** (17.8 dB) | **r=+0.831** (20.8 dB) | **r=+0.784** (19.5 dB) |
| **right margin, invented, vs ground truth** | **r=+0.533** (16.5 dB) | **r=+0.580** (16.6 dB) | **r=+0.472** (15.8 dB) |
| null A: ground-truth *left* vs output *right* | r=+0.241 | | |
| null B: ground-truth *left* vs ground-truth *right* | r=+0.287 | | |
| centre 576 px (blended back from source) | r=+0.985, 29.1 dB | | |

(`control_checks/region.py`, 121 frames, luma.) The two nulls establish what "two strips of this
footage that are not the same place" scores: ~0.25–0.29. Every invented margin scores far above
that, and the left margin scores 0.7–0.8 — the model rebuilt buildings, tram tracks, road surface
and a horse cart close to where they really were.

The centre row is the containment claim: the original survives at r=0.985 / 29.1 dB. Note it is
**not pixel-identical** — the Laplacian blend does alter the source somewhat, which matters if you
were expecting a lossless composite.

### The green cast is real, and changing seed does not fix it

The template warns about "green leftovers" and suggests bigger dilation, a different seed, or a
lossless mask. Measured here, on a source that is **monochrome** — so any chroma at all is an
artefact:

```
band scan of chroma across the output width (128 = neutral; green = U<128 AND V<128)
  x=   0  U=128.29 V=128.20     <- outer margin, neutral
  x= 252  U=126.69 V=126.48     <- inside the left seam: green
  x= 336  U=126.76 V=126.64     <- inside the left seam: green
  x= 588  U=128.02 V=128.01     <- original centre, neutral
  x= 924  U=126.34 V=126.75     <- inside the right seam: green
  x=1008  U=126.18 V=126.73     <- inside the right seam: green
  x=1260  U=127.76 V=128.33     <- outer margin, neutral
```

It is concentrated in a ~150 px band on the *synthesised* side of each seam, and it is
**seed-invariant**: U/V in that band were 126.73/126.56, 126.81/126.75, 126.86/126.62 across the
three seeds. The template's "try another seed" remedy does not work.

**It is not a green fill leaking through.** A diagnostic graph
(`LoadVideo → resize → ImagePadForOutpaintTargetSize → SaveVideo`, 7 s, no diffusion) measured the
pad region as **neutral grey, Y=125 U=128 V=128**. Nothing green is composited under the mask in
this template. The cast is produced by the diffusion itself — the model colorises the region it
invents, and lands on green, while the blended-back original stays monochrome.

The average deviation is small (~1.7/255) but it is visible, because it sits on the buildings
rather than being spread over the frame. On a **colour** source it would most likely read as a
colour-grade mismatch instead of "green". Untested remedies: raising the two
`LTXVLaplacianPyramidBlend.mask_low_res_dilation` values (6 stage 1 / 5 stage 2, not currently
exposed as a flag) — unlikely to help, since the cast peaks 130 px *inside* the generated region
rather than at the edge — and a post-hoc desaturation, which is a workaround, not a fix.

---

## Inputs and tuning knobs

| knob | flag | default | notes |
|---|---|---|---|
| **target size** | `--target-width` / `--target-height` | 1344 / 768 | The whole point. 2.33x widening was verified. A smaller extension is untested but should only be easier. |
| **source video** | `--video` | `iclora_outpaint_576x768.mp4` | Multiples of 64, `length % 8 == 1`, **must have an audio stream** (silent AAC is fine). |
| **`prompt`** | positional | — | Describe the **whole** scene, T2V-style, not the edit. |
| `seed` / `seed2` | `--seed` / `--seed2` | — | Note **seed order is not node-id order** in this template: the stage-2 sampler has the *lower* id, and the builder assigns by dependency so `--seed` lands on the composition-deciding stage 1. |
| `--feathering` | | 0 | `ImagePadForOutpaintTargetSize`. **Untested away from 0.** |
| blend dilation | *not exposed* | 6 / 5 | `LTXVLaplacianPyramidBlend.mask_low_res_dilation`. The template calls dilation "crucial". Edit the JSON to change it. **Untested.** |
| `--lora-strength` | | 1.0 | **Untested away from 1.0.** |
| `--no-audio-ref` | | off | Splices out the frozen-audio branch. **Untested.** |
| stage-2 sigmas | — | `0.7250, 0.4219, 0.0` | Differs from Union-Control's 4-value list. |
| `cfg` / `negative` | | 1.0 / `""` | Negative is **inert at cfg 1.0**. |

---

## Known-unverified

- **Every remedy for the green cast.** Dilation, feathering and a lossless mask were all left
  untested; only "different seed" was tested, and it failed.
- **Extensions other than 2.33x horizontal.** Vertical extension and asymmetric targets are wired
  and unrun.
- **Frozen audio with a non-silent source.** The prepared asset is silent, so the freeze path is
  proven to *work* but has never been shown to carry real sound. `--no-audio-ref` is untested.
- `--feathering`, `--lora-strength`, blend dilation, `--enhance` — wired, parameter-faithful,
  never run.
- The source is 1906 film and its subjects are long dead; the workflow **preserves people from its
  source** by design, so a modern source raises a likeness question the licence does not answer.
