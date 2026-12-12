# LTX-2.5 — text to video, single stage (with audio)

**File:** `ltx25_t2v_single_stage.json` (API format, 20 nodes)
**Status:** ratified — verified across 17 headless generations, 0 failures.
**Derived from:** `LTX-2.5_T2V_I2V_Single_Stage_Distilled.json`, shipped in ComfyUI-LTXVideo's
`example_workflows/2.5/`.

The **fast iteration workflow**: 960x544 in ~17 s. Use this to explore prompts and seeds, then
re-run keepers through [two-stage](ltx25_t2v_two_stage.md) for the finished render.

Like H3, LTX-2.5 generates **video and synchronized audio jointly** — describe the sound in your
prompt. Unlike H3, it has a real `CFGGuider`, so **negative prompts and CFG are available**.

---

## Requirements

> **ComfyUI 0.32.0 or newer is mandatory.** LTX-2.5 cannot run on 0.30.0 at all — three
> independent blockers: core hardcodes the Gemma**3** text encoder so the Gemma4 encoder fails to
> unpack, the 2.5 video VAE is a new diffusion-decoder format built with the wrong conv class, and
> `comfy_kitchen` < 0.2.28 lacks `na3d`. Support landed upstream in `57ce8e1a`. The image pins
> this via `ARG COMFYUI_VERSION`.

| | |
|---|---|
| VRAM | ~75 GiB resident (flat — does not scale with resolution or length) |
| Host RAM | tight — see [Operational notes](#operational-notes) |

Models:

| file | category |
|---|---|
| `ltx-2.5-22b-distilled-transformer-bf16.safetensors` | `diffusion_models` |
| `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` | `text_encoders` (encoder) |
| `gemma4_e2b_it_bf16.safetensors` | `text_encoders` (prompt enhancer, optional) |
| `ltx-2.5-video-vae-bf16.safetensors` | `vae` |
| `ltx-2.5-audio-vae-bf16.safetensors` | `vae` |

`ltx-2.5-duration-head-bf16.safetensors` is on disk but **referenced by no 2.5 workflow** — optional.

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
./run.sh "A wide shot of a calm ocean wave rolling onto a sandy beach. Sound of surf." 111111
./verify.sh ../../output/video/LTX25_single_s111111_00001_.mp4
```

`run.sh` prints the **host** path, wall-clock seconds and peak VRAM. `verify.sh` exits 0 on PASS,
1 on all-black / frozen / undecodable. `build_workflow.py` regenerates the JSON for any parameters.

To submit directly, `POST` the JSON to `/prompt` as `{"prompt": <json>}`.

**Reproducibility:** the graph is deterministic — resubmitting the same JSON with the same seed
reproduced a prior run exactly (identical luma to 2 dp, identical frame deltas).

### Measured cost

| resolution | wall-clock | peak VRAM |
|---|---|---|
| 704x384 | ~10 s | ~73 GiB |
| **960x544 (default)** | **17–18 s** | 75.0 GiB |
| 1280x704 | ~37 s | ~75 GiB |
| 2560x1408 | 123 s | ~76 GiB |

Time is ~linear in pixels and **sub-linear in length** (241 frames = 2.1x the time of 121).
VRAM is flat at ~75 GiB regardless. **Wall-clock binds, not memory.**

---

## Inputs and tuning knobs

Ordered by impact. Flags are `run.sh` / `build_workflow.py` flags.

| knob | flag | default | notes |
|---|---|---|---|
| **`prompt`** | positional | — | Highest impact. LTX-2.5 wants **long, detailed** prompts — see the [official prompting guide](https://docs.ltx.io/open-source-model/usage-guides/prompting-guide). Describe the audio: it is generated jointly (measured −29 to −35 dB with "Sound of surf"; silence would be −91). |
| **`seed`** | `--seed` | — | Cheapest knob at 17 s/run. Changes composition *and* motion (mean frame-delta 1.35–1.91 across three seeds at identical settings). Sample widely before tuning anything else. |
| **two-stage** | `--two-stage` | off | The main quality lever — see [two-stage doc](ltx25_t2v_two_stage.md). |
| **resolution** | `--width` / `--height` | 960x544 | Multiples of 32. Verified 512x320 / 704x384 / 960x544 / 1280x704. |
| **`length`** | `--seconds` / `--length` | 121 | **Must satisfy `length % 8 == 1`** — 25, 41, 121, 241, … Hard cap **1000 frames** (~41 s @ 24 fps). 121 frames = 5.04 s. Verified PASS at 241. *(Note: different grid from H3's `% 17 == 5`.)* |
| **stage-1 sigmas** | `--sigmas` | 8 steps | **This is a sigma *list*, not a step count** — the distilled model uses a hardcoded `ManualSigmas` schedule. A trimmed 5-step list runs in 14 s and passes but visibly loses motion (delta 1.29 vs 1.91). Fine for previews; **8 is the tuned default — do not raise it blindly.** |
| `cfg` | `--cfg` | 1.0 | Template says *"keep close to 1"*. **Untested away from 1.0.** |
| `negative` | `--negative` | `""` | **Inert at the default `cfg 1.0` — do not rely on it.** The graph does use a real `CFGGuider`, but a controlled A/B at a fixed seed showed the negative branch cancels at cfg 1.0: output PSNR **53.1 dB** against a 54.5 dB re-encode floor, with motion metrics identical to 3 dp. (A real prompt change scores 19.7 dB.) It would only take effect at cfg > 1, which the template advises against. |
| `sampler` | `--sampler` | `euler_ancestral` | Template invites exploring. **Untested.** |
| prompt enhancer | `--enhance` | **off** | Template ships it *on*; it rewrites your prompt with `gemma4-e2b`. Defaulted off here for reproducibility and RAM. Parameters are replicated faithfully. **Untested — verify before relying on it.** |
| `weight_dtype` | `--weight-dtype` | `default` | bf16 fits comfortably; no need for fp8. |
| decode tiling | `--tile` | `512,64,128,32` | Larger tiles are faster and use more VRAM. |

---

## Prompting

LTX-2.5 rewards long, detailed prompts — the opposite of terse tag-style prompting.
Include the audio description.

The failure modes documented for [H3](../minimax-h3/minimax_h3_t2v.md#failure-modes-observed-over-25-generations)
are largely **model-agnostic prompting lessons** and worth reading first — particularly that
multi-beat timecoded storyboards cause scene re-staging, and that stability trades against motion.
They were catalogued on H3 and have **not** been systematically re-tested on LTX-2.5.

---

## Operational notes

- Peak VRAM is read with `nvidia-smi -i $GPU_INDEX`, the host GPU the lane runs on (`COMFY_GPU` in `.env`); other GPUs read zero.
- LTX-2.5 sits at ~75 GiB of the 96 GiB card. **LTX-2.5 and H3 will not co-reside** — ComfyUI
  evicts between them, costing a reload.
- **Host RAM is the real constraint** (~31 GiB, often 1–5 GiB free with models loaded). The
  MultiGPU memory watchdog resets the executor cache above 85% host RAM, costing a ~30 s model
  reload. Never fatal across 17 runs, but run one generation at a time.
- `ComfyUI/input/` lives in the container's writable layer and is wiped by a recreate.
  `run.sh --image` re-uploads automatically, so i2v is self-healing.

## Known-unverified

- **Audio quality has never been assessed** by anything in this pipeline. Objective facts only:
  48 kHz stereo AAC, −28 to −35 dB, non-silent.
- `cfg` away from 1.0, alternate samplers and `--enhance` are wired and parameter-faithful but
  **untested**. Negative prompts have now been tested and are **inert at cfg 1.0** — see the knob
  table.
- **Lighting compliance is seed-dependent.** An identical prompt produced flat beauty light on one
  seed and correct hard rim lighting on three others. If the light is wrong, change the seed before
  rewriting the prompt.
