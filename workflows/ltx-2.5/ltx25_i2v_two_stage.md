# LTX-2.5 — image to video, two stage (with audio)

**File:** `ltx25_i2v_two_stage.json` (API format, 34 nodes)
**Status:** ratified — verified in the i2v run set, 0 failures.
**Derived from:** `LTX-2.5_T2V_I2V_Two_Stage_Distilled.json` (ComfyUI-LTXVideo `example_workflows/2.5/`).

The **finished-render i2v workflow**: animates a still, then refines through a x2 latent spatial
upscale and 3 further steps. Default 960x544 input yields **1920x1088**.

Combines [i2v single-stage](ltx25_i2v_single_stage.md) and
[t2v two-stage](ltx25_t2v_two_stage.md) — read those for the underlying behaviour.

---

## Requirements

Identical to [t2v two-stage](ltx25_t2v_two_stage.md#requirements). **ComfyUI 0.32.0+ is
mandatory**, and the upscaler must live in **`latent_upscale_models`** (not core's
`upscale_models`):

| file | category |
|---|---|
| `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | `latent_upscale_models` |

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
./run.sh "the sea begins to move, gentle swell. Sound of surf." 555555 --two-stage --image /path/to/still.png
./verify.sh ../../output/video/LTX25_i2v_two_s555555_00001_.mp4
```

`--image` accepts any local path and uploads automatically, which keeps this working across
container recreates (`ComfyUI/input/` is in the writable layer and gets wiped).

### Measured cost

| config | output | wall-clock | peak VRAM |
|---|---|---|---|
| 960x544, 121 frames | 1920x1088 | ~62 s | ~76 GiB |

~3.3x single-stage i2v, for ~1 GiB more VRAM.

### Recommended loop

```bash
./run.sh "prompt" 444444 --image still.png                # ~19 s — find the seed you want
./run.sh "prompt" 444444 --two-stage --image still.png    # ~62 s — same shot, sharper
```

Stage 2 refines rather than re-rolls: at a fixed seed the composition holds, so the preview is a
faithful preview.

---

## Inputs and tuning knobs

The union of the i2v and two-stage knobs. See the
[t2v single-stage table](ltx25_t2v_single_stage.md#inputs-and-tuning-knobs) for the shared set.

| knob | flag | default | notes |
|---|---|---|---|
| **input image** | `--image` | — | Any local path; auto-uploaded. |
| **`img_strength`** | `--img-strength` | 0.7 stage 1, **1.0 stage 2** | Note the stages differ: stage 2 pins fully to its stage-1 result. **Untested away from defaults.** |
| **stage-2 sigmas** | `--sigmas2` | 3 steps | Sigma *list*, not a count. |
| `cfg` / `cfg2` | `--cfg` / `--cfg2` | 1.0 / 1.0 | Keep close to 1. **Untested otherwise.** |
| `sampler` / `sampler2` | `--sampler` / `--sampler2` | `euler_ancestral` / `euler` | The stages deliberately differ. **Untested.** |
| **`length`** | `--seconds` / `--length` | 121 | **`length % 8 == 1`**, cap 1000 frames. |
| decode tiling | `--tile` | `512,64,128,32` | Matters most here — decoding at 2x resolution. |

---

## Operational notes

Same as [t2v single-stage](ltx25_t2v_single_stage.md#operational-notes). This is the heaviest of
the four workflows at ~76 GiB and ~62 s, but still well inside the 96 GiB card.

## Known-unverified

- **Audio quality has never been assessed.** Objective facts only: 48 kHz stereo AAC, non-silent.
- The two-stage sharpening benefit was characterised on **one calm seascape**; faces, text and
  foliage will stress the upscaler harder and are untested.
- `img_strength`, `cfg`, negative prompts, alternate samplers and `--enhance` are all untested.
