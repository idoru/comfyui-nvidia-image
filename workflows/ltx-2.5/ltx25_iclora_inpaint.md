# LTX-2.5 IC-LoRA — Inpaint (regenerate a masked region of a video)

**File:** `ltx25_iclora_inpaint.json` (API format, 52 nodes, two stages — the largest graph here)
**Status:** ratified — 3 consecutive successes at 3 seeds, 0 failures. Mask respect is
**near-perfect and measured**. No green fringing was observed.
**Derived from:** `LTX-2.5_ICLoRA_Inpaint_Two_Stage_Distilled.json`, flattened by `flatten.py`.

Regenerates a masked region inside a source video. Same LoRA and the same two-stage
decode-and-Laplacian-blend-back structure as [Outpaint](ltx25_iclora_outpaint.md), but the mask is
**supplied as a video** rather than generated. Stage 1 runs at half resolution, stage 2 at full.

---

## Requirements

Everything in [`ltx25_t2v_single_stage.md`](ltx25_t2v_single_stage.md#requirements), plus:

| file | category |
|---|---|
| `ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors` | `loras` (shared with Outpaint) |
| `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | `latent_upscale_models` |

**Two videos**, the most demanding input requirement of the six:

- **source**, multiples of 64, `length % 8 == 1`, **with an audio stream** — the audio is frozen,
  not generated. Prepared at 1024x576, 121 frames.
- **mask video**, B&W, **white = inpaint, black = keep**, matching the source's frame count and
  size. Read via `GetVideoComponents → ImageToMask(channel=red)`.

The prepared mask is drawn procedurally by `assets/prep_assets.sh` with `drawbox` and time
expressions, so it tracks the camera pan across the subject. Verified by compositing it over the
source at frames 0/60/120, and confirmed at runtime by the results below.

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
cd workflows/ltx-2.5
./run_inpaint.sh "A small bright red apple sits on the round gilded opening on the lid of a black \
lacquered music box, on a white cloth backdrop. Quiet room tone." 7105
./verify.sh ../../output/video/LTX25_inpaint_s7105_00001_.mp4
```

Prompting note from the template, confirmed here: **it is not an edit tool.** Write a normal
T2V-style description of what the region should contain, or no prompt at all to have it fill to
match the surroundings.

### Measured cost

| | wall-clock | peak VRAM | min host RAM free |
|---|---|---|---|
| **1024x576, 121 frames, two stages** | **24–51 s** | 75.1–75.8 GiB | 1653 MiB |

Despite being the largest graph (52 nodes), it is cheaper than Outpaint because the working
resolution never exceeds the source — Outpaint pads to 1344x768 first. Host RAM was comfortable.

---

## Control efficacy — the evidence

Two things have to be true: the mask must be **respected** (nothing outside it changes), and the
region inside must actually be **replaced with what was asked for**.

The test prompt was chosen so the second claim is unmissable: the source shows a blue-green singing
bird on a gilded grille; the prompt asks for a **red apple**.

| region | seed 7105 | seed 7115 | seed 7125 |
|---|---|---|---|
| **inside the mask** | r=+0.512, 16.4 dB | r=+0.562, 16.8 dB | r=+0.540, 15.2 dB |
| outside, left third | **r=+1.000, 41.1 dB** | **r=+1.000, 40.9 dB** | **r=+1.000, 40.5 dB** |
| outside, right third | r=+0.999, 36.6 dB | r=+0.999, 36.7 dB | r=+0.999, 36.5 dB |

(`control_checks/region.py`, source vs output, 121 frames, luma.) Outside the mask the output is
the source to within 36–41 dB — a re-encode floor, not a generation. Inside, it is a different
image. **The mask is respected almost exactly.** This is the cleanest containment of the six, and
much tighter than Outpaint's blend-back (which measured 29.1 dB on its preserved centre).

Visually: seeds 7105 and 7115 put a **red apple** on the grille, correctly occluded by the lid and
tracking the camera pan for all 121 frames. Seed 7125 removed the bird and left the grille bare —
a plausible fill, but not the prompted object. So **2 of 3 seeds honoured the described content**;
all 3 honoured the mask. Seed is the lever when the described object does not appear.

**No green fringing was observed here**, in contrast to Outpaint. The seams are clean. The
difference is that this source is in colour, which is consistent with the Outpaint diagnosis that
the "green" is the model colorising a synthesised region rather than a green fill leaking through
the mask.

---

## Inputs and tuning knobs

| knob | flag | default | notes |
|---|---|---|---|
| **mask geometry** | `--mask` | `iclora_inpaint_mask_1024x576.mp4` | Dominant. White = inpaint. Must match the source's frame count and size. |
| **source video** | `--video` | `iclora_inpaint_1024x576.mp4` | Multiples of 64, `length % 8 == 1`, **must have an audio stream**. |
| **`prompt`** | positional | — | T2V-style description of the region's *content*, not an instruction. Empty = fill to match surroundings (**untested**). |
| `seed` / `seed2` | `--seed` / `--seed2` | — | **Seed order is not node-id order** in this template; the builder assigns by dependency so `--seed` lands on stage 1. The dial to reach for when the described object does not appear. |
| `--mask-dilate1` / `--mask-dilate2` | | 15 / 30 | `LTXVDilateVideoMask` spatial radius, half-res / full-res. **Untested away from the template values.** |
| blend dilation | *not exposed* | 6 / 5 | `LTXVLaplacianPyramidBlend.mask_low_res_dilation`. Edit the JSON. **Untested.** |
| `--lora-strength` | | 1.0 | **Untested.** |
| `--no-audio-ref` | | off | Splices out the frozen-audio branch. **Untested.** |
| stage-2 sigmas | — | `0.7250, 0.4219, 0.0` | |
| `cfg` / `negative` | | 1.0 / `""` | Negative is **inert at cfg 1.0**. |

---

## Known-unverified

- **Empty-prompt fill.** The template's recommended mode for "match the surroundings" was never
  run.
- **Mask dilation.** Both `--mask-dilate1/2` and the blend dilations were left at template values.
  Since nothing went wrong, nothing was learned about their effect.
- **Larger or faster-moving masks.** The verified mask is one small, well-separated, slowly-panning
  element. A mask covering a large fraction of frame, or one that lags a fast subject, is untested
   — the prep notes flag mask lag as the expected failure mode.
- **Audio.** Frozen from the source and measured identical across seeds (−33.8 dB mean, −17.1 dB
  peak, 48 kHz stereo AAC). Nobody has listened to it.
- `--lora-strength`, `--no-audio-ref`, `--enhance` — wired, never run.
- The subject is a CC0 automaton with **no people in it**; this workflow blends its source back
  into the output, so a source containing a person raises a likeness question.
