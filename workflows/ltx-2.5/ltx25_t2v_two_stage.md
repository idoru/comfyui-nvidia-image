# LTX-2.5 — text to video, two stage (with audio)

**File:** `ltx25_t2v_two_stage.json` (API format, 29 nodes)
**Status:** ratified — 3 seeds verified, plus a resolution sweep. 0 failures.
**Derived from:** `LTX-2.5_T2V_I2V_Two_Stage_Distilled.json` (ComfyUI-LTXVideo `example_workflows/2.5/`).

The **finished-render workflow**. Identical to [single-stage](ltx25_t2v_single_stage.md) plus a
x2 latent spatial upscale and 3 further sampling steps, so the default 960x544 comes out at
**1920x1088**.

---

## The one thing to understand

**Stage 2 is a refinement, not a re-roll.** At the same seed the composition is essentially
identical to single-stage — you are not gambling a new sample. It is genuinely sharper: in a 1:1
crop, foam gains real texture and individual ripples resolve where single-stage is soft.

This makes the efficient loop:

```bash
./run.sh "prompt" 111111              # 17 s — iterate seeds here
./run.sh "prompt" 111111 --two-stage  # 58 s — re-render the keeper, same shot, sharper
```

**Now confirmed across 6 subjects**, including a human face, a bird in flight, liquid pouring and
an oil painting: stage-2 output scores **26.6–33.0 dB PSNR** against its own stage-1 result, versus
a 19.7 dB "genuinely different content" floor. The refinement behaviour holds — it is not a
seascape-only result.

Still untested: legible text, and dense foliage at scale.

---

## Requirements

Identical to [single-stage](ltx25_t2v_single_stage.md#requirements) — **ComfyUI 0.32.0+ is
mandatory** — plus one extra model:

| file | category |
|---|---|
| `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | `latent_upscale_models` |

Note that category: the LTX upscaler resolves through **`latent_upscale_models`**, registered by
ComfyUI-LTXVideo. It is *not* core's `upscale_models`, and putting it there will not work.

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
./run.sh "A wide shot of a calm ocean wave rolling onto a sandy beach. Sound of surf." 111111 --two-stage
./verify.sh ../../output/video/LTX25_two_s111111_00001_.mp4
```

### Measured cost

| input resolution | output | wall-clock | peak VRAM |
|---|---|---|---|
| **960x544 (default)** | **1920x1088** | **58–61 s** | 76.0 GiB |
| 1280x704 | 2560x1408 | 123 s | ~76 GiB |

Against single-stage: **~3.3x the time, ~1 GiB more VRAM.**

For perspective on the alternative: H3 needs ~260 s to reach 1344x768. This reaches **1920x1088 in
~60 s** — a higher-resolution final in under a quarter of the time.

---

## Inputs and tuning knobs

Everything in the [single-stage knob table](ltx25_t2v_single_stage.md#inputs-and-tuning-knobs)
applies. Stage-2-specific additions:

| knob | flag | default | notes |
|---|---|---|---|
| **stage-2 sigmas** | `--sigmas2` | 3 steps | A sigma *list*, like stage 1. The refinement pass. |
| `cfg2` | `--cfg2` | 1.0 | Stage-2 guidance. Keep close to 1. **Untested away from 1.0.** |
| `sampler2` | `--sampler2` | `euler` | Note stage 1 defaults to `euler_ancestral`, stage 2 to plain `euler`. **Untested.** |
| decode tiling | `--tile` | `512,64,128,32` | Matters more here — stage 2 decodes at 2x resolution. |

Length and frame-grid rules are unchanged: **`length % 8 == 1`**, cap 1000 frames.

---

## Operational notes

Same as [single-stage](ltx25_t2v_single_stage.md#operational-notes). The upscale pass adds only
~1 GiB VRAM, so if single-stage fits at a given resolution, two-stage almost certainly does too —
the cost is time.

## Known-unverified

- **Audio quality has never been assessed.** Objective facts only: 48 kHz stereo AAC, non-silent.
- The refine-not-re-roll behaviour is established across 6 varied subjects. Legible text and dense
  foliage remain untested.
