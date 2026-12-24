# MiniMax H3 — text to video (with audio)

**File:** `minimax_h3_t2v.json` (API format, 14 nodes)
**Status:** ratified — 7 headless runs, 0 failures, every output verified with `ffprobe`.
**Derived from:** the `video_minimax_h3_t2v` template shipped in `comfyui_workflow_templates`.

H3 generates **video and synchronized audio together** from a single prompt. The audio is not a
post-process — it comes out of the same sampling pass, which is why the prompt should describe it.

This is the base of the three H3 workflows here, and the other two are documented as differences
from it — read this one first. [i2v](minimax_h3_i2v.md) is this graph with a still wired into the
same conditioner's optional `first_frame`; [r2v](minimax_h3_r2v.md) swaps in a different
checkpoint and conditions on `<Picture i>` / `<Video k>` / `<Audio j>` references.

---

## Requirements

| | |
|---|---|
| ComfyUI | 0.30.0+ (0.32.0 carries three H3 fixes; the image pins 0.32.0) |
| VRAM | ~41–45 GiB peak |
| Host RAM | tight — see [Operational notes](#operational-notes) |

Models, all under the models volume:

| file | category |
|---|---|
| `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `diffusion_models` |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `text_encoders` |
| `minimax_h3_video_vae_fp16.safetensors` | `vae` |
| `minimax_h3_audio_vae_fp32.safetensors` | `vae` |

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
./run.sh "your prompt" 12345 --width 864 --height 480 --seconds 5 --steps 20
./verify.sh ../../output/video/H3_s12345_00001_.mp4
```

`run.sh` prints the **host** path of the video, wall-clock seconds, and peak VRAM.
`verify.sh` exits 0 on PASS, 1 on all-black / frozen / undecodable.

`build_workflow.py` regenerates the JSON for any parameter set; the checked-in
`minimax_h3_t2v.json` is the 864x480 / 124-frame / 20-step default.

To submit the JSON directly, `POST` it to `/prompt` as `{"prompt": <json>}`.

### Measured cost

| config | wall-clock | peak VRAM |
|---|---|---|
| 864x480, 124f, 20 steps | 62–77 s | ~41–42 GiB |
| 864x480, 243f (10 s), 20 steps | 182 s | 43.9 GiB |
| 1344x768, 124f, 20 steps | 260 s | 44.9 GiB |
| 864x480, 124f, 40 / 50 steps | 121 s / 150 s | no higher than at 20 steps |
| 1344x768, 124f, 40 / 50 steps | 485 s / 603 s | no higher than at 20 steps |

Time scales roughly linearly with pixels and with frame count. **VRAM barely moves — wall-clock is
the binding constraint, not memory.**

---

## Tuning knobs

Ordered by impact.

| knob | node | default | notes |
|---|---|---|---|
| **`prompt`** | `104` | — | Highest impact. See [Prompting](#prompting). |
| **`seed`** | `15` (`noise_seed`) | — | Large variance in composition *and in how much motion you get*. Cheapest knob — sample several before touching anything else. |
| **`width`/`height`** | `104` | 864x480 | Native canvas is a **768 px short edge, capped at 1344x768, multiples of 32**. Ladder: 0.4 MP→864x480, 0.6→1056x608, 0.8→1216x672, 0.98→**1344x768 (native cap)**. Beyond ~1 MP you are extrapolating. |
| **`length`** | `104` | 124 | **Must satisfy `length % 17 == 5`** — 39, 56, 124, 175, 243, 362. The API enforces `step: 17`, min 5, max 3600. Trained range is ~124–362 (≈5 s to ≈15 s at 24 fps). Use `--seconds` and let the script snap it. |
| **`steps`** | `9` (`BasicScheduler`) | 20 | Linear time cost. 4-step previews produce valid (rougher) clips — use them for prompt iteration. 40/50 steps (measured on all `h3prec` scenes, `bench_precision.py --steps 40,50`) re-block some shots and sharpen fine detail slightly, but fix no visible 20-step defect. With [LiteCa](#liteca-4050-steps-in-less-time-than-20) they cost less than plain 20 steps. |
| `sampler_name` | `17` | `res_multistep` | The template's choice. Deviate deliberately. |
| `scheduler` | `9` | `simple` | `sgm_uniform`, `karras`, `beta`, … |
| `denoise` | `9` | 1.0 | Leave at 1.0 for pure t2v. |
| `unet_name` | `6` | `..._pruned_int8_convrot` | `_bf16`, `_pruned_bf16`, `_pruned_fp8_scaled` also exist on disk. bf16 should be higher quality but much heavier — **untested, and the host-RAM margin is thin.** |
| `fps` | `91` (`CreateVideo`) | 24 | Container fps only. The model is trained at 24 fps; changing this re-times the clip rather than generating more frames. |

### There is no CFG, and no negative prompt

This workflow uses **`BasicGuider`**, not `CFGGuider`. There is no `cfg` value to tune, and a
negative prompt is not a parameter — adding one means swapping the guider, a structural change.
The same is true of [i2v](minimax_h3_i2v.md) and [r2v](minimax_h3_r2v.md), which share this
sampling half of the graph.

**This is not a reason to reach for LTX-2.5.** LTX-2.5 does have a real `CFGGuider`, but its
negative prompt was measured **inert at its default cfg 1.0** — see the
[workflow index](../README.md#choosing-between-them). Treat both models as having no working
negative prompt at tuned settings.

### LiteCa: 40–50 steps in less time than 20

The image ships `LiteCaH3` ("LiteCa feature cache (MiniMax-H3)", `nodes/liteca_h3`). It is a training-free
[feature cache](https://arxiv.org/abs/2612.06318). Steps 0–7 and every fifth step after them run the transformer,
and the other steps are forecast from those anchors, so 14 of 40 and 16 of 50 steps are computed. Put it between
`UNETLoader` and the guider, or let the bench build it for you: `build_workflow.build(..., liteca={})`.

Measured on the default pruned int8 checkpoint, averaged over the `h3prec` scenes (warm runs):

| | 20 steps | 40 steps | 40 + LiteCa | 50 steps | 50 + LiteCa |
|---|---|---|---|---|---|
| 864x480, 124f | 63.7 s | 121.1 s | **50.9 s** | 149.6 s | **56.0 s** |
| 1344x768, 124f | 249 s | 485 s | **186 s** | 603 s | **211 s** |
| PSNR vs the full 40 / 50-step run | 19.1 / 18.9 dB | — | 23.2 dB | — | 22.6 dB |

LiteCa at 40 or 50 steps was faster than the plain 20-step run on all 96 benchmark clips, and closer to the
full-step result than plain 20 steps in 91 of them. Clips keep the full run's shot. Busy scenes, such as the
crosswalk crowd, differ in small details. Peak VRAM rises by about 10 GiB at 864x480 and 16 GiB at 1344x768.
Side by side: [`bench_precision.py --steps 40,50 --liteca`](bench_precision.py), shown on the comparison
site's `h3prec` page.

Limits, which the node checks and stops on:

- text → video only, with no keyframes, references or masks;
- one model call per step: CFG 1 (`BasicGuider`) and a one-evaluation sampler such as
  `res_multistep` or `euler`;
- batch 1, and no PDD (few-step distilled) heads.

---

## Prompting

The template's own example shows the intended structure, in this order:

1. A paragraph of **look/style** — lens, film stock, lighting, grade.
2. A **timecoded storyboard** of the shot.
3. An explicit **`Audio:`** line — dialogue, SFX, music.

Audio is generated jointly, so the `Audio:` line genuinely affects output. Write it deliberately.

### Failure modes observed over 25 generations

These cost real iterations, so they are worth reading before you start.

1. **Multi-beat timecoded storyboards cause scene re-staging.** The single most common defect — it
   hit *every* first-attempt clip in a 5-clip portfolio; one shot teleported to a different vista
   mid-clip. Despite the template's format, prefer **one framing, one move, one take**.
2. **Rigid repeating man-made patterns do not survive.** Cut-crystal facets, dense signage and
   window grids re-solve every frame. This was not fixable by wording across three attempts — the
   fix that worked was *deleting the failure surface* (plain glass instead of cut crystal).
3. **Texture crawl and feature re-seeding** on fine detail.
4. **Negatives work on habits, not content.** "No traffic cones" produced traffic cones.
5. **Stability trades against motion.** Prompting hard for geometric stability drove one clip to a
   0.38 mean frame-delta — a near-still that still scored well on frame-by-frame review. If you
   care about motion, **measure it**; stills-based judgement will not catch this.
6. Volumetrics render cotton-woolly; energetic water renders glassy; pushing camera speed too far
   (mean delta ~15) melts the mid-shot.

---

## Operational notes

- Watch the GPU the lane runs on: **`nvidia-smi -i $GPU_INDEX`** (`COMFY_GPU` in `.env`); the other
  GPUs read zero.
- **Host RAM is the real constraint** (~31 GiB total, ~2–3 GiB free with models loaded). Run one
  generation at a time and avoid needless ComfyUI restarts — a restart reloads a 32B text encoder.
- H3 and LTX-2.5 do not co-reside in VRAM; ComfyUI evicts between them.

## Known-unverified

**Audio quality has never been assessed.** Objective facts only: AAC stereo, non-silent,
no clipping. Nobody and nothing in the pipeline that produced these has listened to it.
