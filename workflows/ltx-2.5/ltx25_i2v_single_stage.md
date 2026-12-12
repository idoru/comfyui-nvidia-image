# LTX-2.5 — image to video, single stage (with audio)

**File:** `ltx25_i2v_single_stage.json` (API format, 24 nodes)
**Status:** ratified — verified across 4 i2v runs, 0 failures.
**Derived from:** `LTX-2.5_T2V_I2V_Single_Stage_Distilled.json` (ComfyUI-LTXVideo `example_workflows/2.5/`).

Animates a still image. Same graph as [t2v single-stage](ltx25_t2v_single_stage.md) plus an image
input chain: `LoadImage → ResizeImageMaskNode → LTXVPreprocess`, feeding the still in as the
opening condition.

---

## The conditioning is real, and was measured

Frame 0 of an i2v clip scores **28–29 dB PSNR** against the input still, versus **12–13 dB** for a
t2v clip of the same subject — a ~16 dB gap. The output genuinely starts from your image; it is not
merely prompt-similar.

---

## Requirements

Identical to [t2v single-stage](ltx25_t2v_single_stage.md#requirements). **ComfyUI 0.32.0+ is
mandatory.** No extra models beyond the t2v set.

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
./run.sh "the sea begins to move, gentle swell. Sound of surf." 444444 --image /path/to/still.png
./verify.sh ../../output/video/LTX25_i2v_s444444_00001_.mp4
```

`run.sh --image` takes **any local path** and uploads it to ComfyUI for you. This matters:
`ComfyUI/input/` lives in the container's writable layer and is wiped by a container recreate, so
the auto-upload makes i2v self-healing. (Verified by deleting the uploaded file and re-running.)

Submitting the JSON directly requires the image to already exist in `ComfyUI/input/` under the name
referenced by the `LoadImage` node — prefer `run.sh` unless you are managing uploads yourself.

### Measured cost

| config | wall-clock | peak VRAM |
|---|---|---|
| 960x544, 121 frames | ~19 s | ~75 GiB |

Essentially the same as t2v — the preprocessing chain is negligible.

---

## Inputs and tuning knobs

Everything in the [t2v single-stage knob table](ltx25_t2v_single_stage.md#inputs-and-tuning-knobs)
applies. i2v-specific:

| knob | flag | default | notes |
|---|---|---|---|
| **input image** | `--image` | — | Any local path; uploaded automatically. Resized internally by `ResizeImageMaskNode`. |
| **`img_strength`** | `--img-strength` | 0.7 | How hard the still pins the opening frames. Lower = more freedom to diverge, higher = stays closer to your image. **Untested away from 0.7.** |
| **`prompt`** | positional | — | Still matters — it drives the *motion* and the audio, while the image drives the look. Describe what should happen, not just what is in the picture. |

### Resolution and the input image

The workflow resizes internally, so the input need not match the output resolution. The
preprocessing chain uses a `COMFY_DYNAMICCOMBO_V3` encoding that requires the option key as a
string plus **dotted** sub-keys (e.g. `"resize_type.longer_size": 1536`) — `build_workflow.py`
handles this. Hand-editing that node is error-prone; regenerate instead.

---

## Operational notes

Same as [t2v single-stage](ltx25_t2v_single_stage.md#operational-notes).

## Known-unverified

- **Audio quality has never been assessed.** Objective facts only: 48 kHz stereo AAC, non-silent.
- `img_strength` away from 0.7 is untested, as are `cfg`, negative prompts, alternate samplers
  and `--enhance`.
- i2v was verified on a **neutral photographic still**. Stylised or graphic inputs are untested.
