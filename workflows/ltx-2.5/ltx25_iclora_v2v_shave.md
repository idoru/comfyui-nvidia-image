# LTX-2.5 IC-LoRA — V2V Instant-Shave

**File:** `ltx25_iclora_v2v_shave.json` (API format, 29 nodes, single stage)
**Status:** ratified — 3 consecutive successes at 3 seeds plus a 4th smoke test, 0 failures.
**Ratified at `--lora-strength 1.6`, not the template's 1.0** — at 1.0 the LoRA does nothing at
all. This is the single most important fact in this document.
**Derived from:** `LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json`, flattened by `flatten.py`.

Hands every frame of a source video to the IC-LoRA as guide frames and regenerates the clip with
facial hair removed. The source audio is encoded and **frozen**, so the sound is carried through
unchanged rather than regenerated.

---

## The template's shipped strength is a no-op

`strength_model 1.0` — the value shipped in the template and used by every other IC-LoRA here —
**produces no shave**. Measured across a strength ladder at a fixed seed and prompt:

| `--lora-strength` | result |
|---|---|
| 1.0 (template default) | full beard intact. Output is a slightly softened re-render of the source. |
| 1.2 | full beard intact. |
| **1.4** | **clean shave**, identity held |
| **1.6 (ratified)** | **clean shave**, identity held |

At 1.0 this was also invariant to the prompt: a full description naming "clean-shaven", a terse
`"clean shaven"`, and an **empty prompt** (which is what the template itself ships) all left the
beard untouched. It is a strength problem, not a prompting problem.

Quantitatively, source vs output at a fixed seed, by region:

| region | at strength 1.0 | at strength 1.6 |
|---|---|---|
| **jaw / beard** | r=+0.971, 34.4 dB — *unchanged* | **r=+0.376, 17.3 dB — replaced** |
| upper face (eyes, brow) | r=+0.964, 31.9 dB | r=+0.914, 27.0 dB |
| background | r=+0.995, 34.6 dB | r=+0.979, 26.5 dB |
| shoulders | r=+0.996, 37.5 dB | r=+0.961, 24.6 dB |

(`control_checks/region.py`, 121 frames, luma.) At 1.6 the beard region loses ~17 dB while
everything else loses ~8–11 dB. The change is concentrated where it should be. Everything drops
*somewhat* because this workflow regenerates every pixel — there is no blend-back stage, unlike
Inpaint and Outpaint — so a general softening across the frame is inherent, not a bug.

Visually, at 1.6 across three seeds the beard is gone entirely, the man is recognisably the same
man, the jaw and mouth read as real skin, and the head pose matches the source frame for frame.

---

## Requirements

Everything in [`ltx25_t2v_single_stage.md`](ltx25_t2v_single_stage.md#requirements), plus
`ltx-2.3-22b-ic-lora-instant-shave-0.9.safetensors` in `loras`.
`reference_downscale_factor` is 1 → 32-grid. Single stage, so no spatial upscaler is needed.

**The source video must carry an audio stream** — the audio is frozen, not generated, and a source
with no audio stream fails at `VAEEncodeAudio`. Measured: the output's audio is bit-identical in
level across every seed (−46.3 dB mean, −36.3 dB peak), which is itself the proof that the freeze
works.

### The input is generated, not sourced

`assets/make_shave_source.sh` produces the "before" clip with the already-ratified t2v workflow.
This is deliberate: a public-domain licence clears copyright in footage, not the **likeness** of
the people in it, and this workflow digitally alters a face. Generating the subject means no real
person is involved at any point. The t2v defaults are already exactly what Instant-Shave needs —
960x544, 121 frames, 24 fps, real AAC — so there is no ffmpeg step.

```bash
cd workflows/ltx-2.5/assets && ./make_shave_source.sh      # ~32 s, writes iclora_shave_960x544.mp4
```

Run this **first**; the workflow has no input until you do. Iterating the seed on this 30 s step is
the cheapest lever on the whole demo: if the beard is not unmistakable in the "before", nothing
downstream will read. The shipped seed (20260812) produced a strong result first try.

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
cd workflows/ltx-2.5
./run_v2v_shave.sh "A medium close-up portrait of a clean-shaven man in his early forties with \
short cropped hair, seated indoors against a plain warm grey wall, soft window light from camera \
left. He turns his head to face the lens and speaks a few unhurried words. Locked-off camera, \
natural skin texture. Quiet room tone under the soft sound of his voice." 7101
./verify.sh ../../output/video/LTX25_v2v_shave_s7101_00001_.mp4
```

`run_v2v_shave.sh` pins `--lora-strength 1.6`. If you call `run_iclora.sh v2v_shave` directly, pass
it yourself or you will get a no-op.

### Measured cost

| | wall-clock | peak VRAM | min host RAM free |
|---|---|---|---|
| **960x544, 121 frames, strength 1.6** | **33–55 s** | 75.1–77.5 GiB | 1790 MiB |
| the same at strength 1.0 | 33–62 s | 75.1 GiB | 2156 MiB |
| generating the input (t2v) | 32 s | 75.1 GiB | — |

Cheapest of the six, and the whole two-step chain — generate a subject, then transform it — is
about 70 s.

---

## Inputs and tuning knobs

| knob | flag | default here | notes |
|---|---|---|---|
| **`--lora-strength`** | | **1.6** (template: 1.0) | **The primary dial and the one that decides whether anything happens.** Threshold measured between 1.2 (nothing) and 1.4 (full shave). Above 1.6 untested. |
| **source video** | `--video` | `iclora_shave_960x544.mp4` | Multiples of 32, `length % 8 == 1`, **must have audio**. Its size, length and fps drive the generation. |
| `prompt` | positional | — | Much weaker than strength. The template ships it **empty**, and empty works identically to a full description at a given strength. Describe the scene, not the edit. |
| `seed` | `--seed` | — | Single stage, so no `--seed2`. Outputs at three seeds were consistent — all shaved, all holding identity. |
| `--guide-strength` | | 1.0 | `LTXAddVideoICLoRAGuide.strength`. **Untested** — the other candidate dial for the shave/identity trade. |
| `--image` | | off | Conditioning on frame 0 of the source would re-introduce the beard the LoRA is meant to remove. Deliberately off; the node is spliced out entirely rather than bypassed. |
| `--short-side` | | 544 | Keep at the source's own short side. |
| `cfg` / `negative` | | 1.0 / `""` | Negative is **inert at cfg 1.0**. |

---

## Known-unverified

- **Strengths above 1.6, and the 1.2–1.4 interval.** The threshold is bracketed, not located. 1.8+
  may degrade identity; nobody has looked.
- **Whether 1.6 generalises.** The strength finding is from one subject, one prompt, one asset. A
  different face may need a different value — check the output, do not assume.
- **`--guide-strength`.** Never moved off 1.0 on this workflow.
- **Lip-sync.** The audio is frozen from the source while the video is fully regenerated. The mouth
  motion visibly tracks the source, and the audio is unchanged, so sync should hold — but nobody
  has watched it with sound. Level facts only: 48 kHz stereo AAC, −46.3 dB, non-silent.
- **Temporal stability over longer clips.** 121 frames (5.04 s) held identity. Nothing longer was
  run, and with no blend-back stage, drift is the expected failure mode.
- The Méliès fallback asset (`iclora_shave_640x480.mp4`, 73 frames) was **never run** — the
  generated source was used throughout.
