# LTX-2.5 IC-LoRA — Union-Control (structural control from a reference video)

**File:** `ltx25_iclora_union_control.json` (API format, 43 nodes, two stages)
**Status:** ratified — 3 consecutive successes at 3 seeds on the depth path, plus 1 pose and
1 canny run. 0 failures.
**Derived from:** `LTX-2.5_ICLoRA_Union_Control_Distilled.json`, shipped in ComfyUI-LTXVideo's
`example_workflows/2.5/`, flattened by `flatten.py`.

Runs a reference video through an **annotator** (depth / pose / canny), injects the result as an
IC-LoRA guide, and generates a new video that follows that structure while the prompt decides
everything else — subject, material, lighting, era. Stage 1 samples 8 steps at the reference
resolution; stage 2 does an x2 latent upscale and 3 more steps.

This is the most *reusable* of the six: structural control is a capability rather than a trick,
and the annotator pass is a legible middle panel for a three-up explainer.

---

## Requirements

Everything in [`ltx25_t2v_single_stage.md`](ltx25_t2v_single_stage.md#requirements), plus:

| file | category |
|---|---|
| `ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors` | `loras` |
| `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` | `latent_upscale_models` (**not** core's `upscale_models`) |
| `video_depth_anything_vits.pth` | VideoDepthAnything (depth path) |
| `yolox_l.onnx` + `dw-ll_ucoco_384_bs5.torchscript.pt` | `controlnet_aux_ckpts` (pose path) |

The IC-LoRA is an **LTX-2.3 adapter on an LTX-2.5 base** — that is what the template ships. It
works; see the evidence below.

**Reference video geometry is not free.** `reference_downscale_factor` in this LoRA's metadata is
**2**, which the graph turns into a resize grid of **64**. Both dimensions of the reference must be
multiples of 64 or the resize *floors* them (544 silently becomes 512, and the aspect shifts).
The prepared asset is natively 768x576 so every resize in the graph is a no-op. Length, fps and
resolution are all read off the reference at runtime; the reference must be **121 frames** (or any
`length % 8 == 1`).

Audio is **generated**, not taken from the reference — describe the sound in the prompt.

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
cd workflows/ltx-2.5
./run_union_control.sh "A forward camera move through a narrow canyon of red sandstone walls, \
fine dust hanging in the air, hard midday sunlight from above. Sound of wind and gravel." 7102
./verify.sh ../../output/video/LTX25_union_control_s7102_00001_.mp4
```

`--control pose` and `--control canny` switch annotator. Switching is a **rewire, not a widget** —
the template hard-wires depth and leaves the other two disconnected; `build_iclora_workflow.py`
rebuilds the branch.

To render the annotator output on its own (for the middle panel, and to sanity-check the control
signal before spending a generation), `control_checks/mkdepth.py` builds an 8-node depth-only
graph: **6 s for 121 frames, no diffusion**.

### Measured cost

| | wall-clock | peak VRAM | min host RAM free |
|---|---|---|---|
| **depth, 768x576 → 1536x1152** | **55–87 s** | 76.1–77.5 GiB | 936 MiB |
| pose, same geometry | 71 s | 76.2 GiB | 1242 MiB |
| canny, same geometry | 44 s | 76.2 GiB | 1640 MiB |
| depth annotator alone (121 frames) | 6 s | — | — |
| DWPose annotator alone (121 frames) | ~30 s | — | — |

The spread within a setting is model-load, not sampling: the first run after a different graph pays
~30 s of reload. Back-to-back runs of the same graph are the low end.

**Host RAM got down to 936 MiB free** on this workflow — the tightest of the six, because
VideoDepthAnything stays resident alongside the transformer. It never failed across 5 runs, but
this is the one to run alone.

---

## Control efficacy — the evidence

"It ran" says nothing about whether the control did anything. The test: **run the same depth
annotator over the generated output and correlate it against the annotator output for the
reference**. If the generation followed the depth field, the two depth maps agree.

The comparison is against a **no-control baseline**: the ratified t2v workflow, same prompt, same
seed, same 1536x1152 output, no reference video at all.

| run | mean per-frame Pearson *r* of output depth vs reference depth |
|---|---|
| union-control depth, seed 7102 | **+0.815** |
| union-control depth, seed 7112 | **+0.842** |
| union-control depth, seed 7122 | **+0.838** |
| t2v, same prompt and seed, **no control** | +0.530 |

(`control_checks/corr.py`, 121 frames each, luma at 96x72.) The baseline is not zero because the
prompt itself asks for a receding corridor, which has a broadly similar depth profile — which is
exactly why the baseline is the right null, and why the +0.29 gap is the real signal.

Visually the result is unambiguous: the 1900 tram reference is a flag-lined street receding to a
vanishing point; the output is a red sandstone canyon whose **walls sit exactly where the buildings
were**, with the road and vanishing point in the same place, and the forward camera move preserved.
Content is replaced, structure is kept. The uncontrolled baseline puts the canyon somewhere else
entirely.

**Pose is equally convincing and is not too slow.** DWPose runs on CPU here (`onnxruntime` in this
image offers only `AzureExecutionProvider` and `CPUExecutionProvider`, and
`comfyui_controlnet_aux` warns at startup that DWPose "might run very slowly") — but measured, it
is **~30 s for 121 frames at 768x576**, which brings the whole two-stage graph to 71 s. Against
Edison's *Sandow* (1894), the output is a bronze statue matching the source's arm-cross,
flex and stance frame for frame. Pose is usable; the startup warning overstates the cost at this
size.

---

## Inputs and tuning knobs

Ordered by impact.

| knob | flag | default | notes |
|---|---|---|---|
| **reference video** | `--video` | `iclora_union_768x576.mp4` | Dominant. Sets output size, length and fps. **Both dimensions must be multiples of 64**; `length % 8 == 1`. Must exist in `ComfyUI/input` — `run_iclora.sh` re-uploads every run. |
| **`--control`** | `--control` | `depth` | `depth` is the strongest and cheapest verified path. `pose` verified, ~30 s extra, best on an isolated figure. `canny` verified but a weaker, over-constraining signal on textured footage. |
| **`prompt`** | positional | — | Decides everything the depth field does not. Audio is generated jointly — describe it. |
| `seed` / `seed2` | `--seed` / `--seed2` | — | `--seed2` defaults to `seed+1` and drives the stage-2 refinement. Seed changes content freely; measured control fidelity was stable across seeds (r 0.815–0.842). |
| `--lora-strength` | | 1.0 | Template value. **Untested away from 1.0 on this workflow** — but see the shave doc: on that LoRA 1.0 was a no-op, so do not assume the shipped value is tuned. |
| `--guide-strength` | | 1.0 | `LTXAddVideoICLoRAGuide.strength`. The dial for how rigidly the structure is enforced. **Untested.** |
| `--short-side` | | 576 | Keep at the reference's own short side so the resizes stay no-ops. |
| depth params | `--depth-model` / `--depth-input-size` / `--depth-max-res` | `vits` / 518 / 960 | `vits` was sufficient at 768x576; larger variants untested. |
| canny params | `--canny-low` / `--canny-high` | 100 / 200 | |
| stage-2 sigmas | — | `0.85, 0.7250, 0.4219, 0.0` | Note this **differs** from Inpaint/Outpaint's 3-step list, which starts at 0.7250. |
| `cfg` | `--cfg` | 1.0 | |
| `negative` | `--negative` | `""` | **Inert at cfg 1.0** — measured on the t2v workflow, same `CFGGuider`. |
| enhancer | `--enhance` | off | **Untested.** |

---

## Known-unverified

- **`--lora-strength` and `--guide-strength` away from 1.0.** Both are wired and both are plausible
  dials for "too rigid / too loose", and neither was tested. Given that the Instant-Shave LoRA
  turned out to be inert at its shipped 1.0, the shipped value here should not be assumed optimal
  either — it merely demonstrably works.
- **Whether control fidelity survives the x2 upscale.** `LTXVCropGuides` removes the guides before
  stage 2, so stage 2 refines unguided. The r ≈ 0.83 above is measured on the *final* 1536x1152
  output, so whatever degradation exists is already inside that number, but stage 1 was never
  decoded separately for comparison.
- **Canny** ran once and passed the mechanical checks; its control efficacy was not measured the
  way depth's was.
- **Audio quality.** Objective facts only: 48 kHz stereo AAC, mean −45.2 dB, non-silent. Nobody has
  listened to it. This is the quietest audio of the six and is worth checking before publishing.
- The reference used here has no recognisable face. Depth and pose discard identity by
  construction; **canny does not** — an edge map of a face can stay recognisable, which is a
  likeness question independent of the footage licence.
