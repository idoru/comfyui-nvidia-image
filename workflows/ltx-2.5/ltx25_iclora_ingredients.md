# LTX-2.5 IC-LoRA — Ingredients (a reference sheet steers the clip)

**File:** `ltx25_iclora_ingredients.json` (API format, 30 nodes, single stage)
**Status:** ratified — 3 consecutive successes at 3 seeds, 0 failures. All three reference
elements carried into all three outputs.
**Derived from:** `LTX-2.5_ICLoRA_Ingredients_Single_Stage_Distilled.json`, flattened by
`flatten.py`.

Takes one **reference sheet** — a single image with the elements you want (characters, props,
wardrobe, a location) laid out side by side — holds it on every frame via `RepeatImageBatch`, and
injects it as the IC-LoRA guide so those elements steer the whole clip. The sheet does **not**
become the first frame.

This is the most genuinely useful of the six in production: character and prop consistency is what
video models are worst at.

---

## Requirements

Everything in [`ltx25_t2v_single_stage.md`](ltx25_t2v_single_stage.md#requirements), plus
`ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors` in `loras`.
`reference_downscale_factor` is 1 → 32-grid. Single stage; no spatial upscaler.

**The sheet's aspect ratio becomes the video's aspect ratio.** `EmptyLTXVLatentVideo` takes
width/height from `GetImageSize` of the resized guide, so a 3:1 contact strip would produce a 3:1
video. The prepared sheet is built 16:9 at **960x544** with three subjects, one per third, so the
prompt can refer to them by position.

Audio is **generated**, not sourced — describe the sound.

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
cd workflows/ltx-2.5
./run_ingredients.sh "The brown eagle from the left of the reference sheet flies over the red \
rocky Martian landscape from the right of the sheet, while the large tethered gas balloon from the \
middle of the sheet drifts in the sky behind it. Sound of wind and slow wingbeats." 7108
./verify.sh ../../output/video/LTX25_ingredients_s7108_00001_.mp4
```

The prompt should **name the elements by their position on the sheet**. That is how the verified
prompt is written and it worked at every seed; whether the positional phrasing is load-bearing was
not isolated.

### Measured cost

| | wall-clock | peak VRAM | min host RAM free |
|---|---|---|---|
| **960x544, 121 frames** | **58–68 s** | 75.1–77.0 GiB | 2019 MiB |

Notably slower than plain t2v at the same geometry (~17 s) — the guide is repeated onto every
frame, so the sampler carries a full-length guide batch.

---

## Control efficacy — the evidence

The sheet is three deliberately incongruous non-person subjects: an **Audubon eagle** (left), an
**1868 captive-balloon engraving** (middle), and a **Curiosity Mars panorama** (right).
Incongruity is the point — it is unmistakable whether each element was carried through.

The control is a **plain t2v run at the same seed** with an equivalent prompt and no sheet
("An eagle flies over a red rocky Martian landscape while a large tethered gas balloon drifts in
the sky behind it").

| | with the sheet (3 seeds) | t2v baseline, no sheet |
|---|---|---|
| terrain | grey-brown rubble-strewn plain, hazy flat horizon, pale washed-out sky — **the Curiosity panorama** | bright orange-red canyon country under a **blue sky** |
| balloon | **netted, tethered, gondola-slung Victorian gas balloon** — the engraving's construction, down to the net lines and tether | generic modern **striped hot-air balloon** |
| eagle | large brown raptor with the plate's wing shape | a bird |

Both distinguishing elements — the specific Mars palette and horizon, and the *type* of balloon —
came from the sheet and not from the prompt, which described neither in that detail. All three
seeds carried all three elements.

### The two odd shipped settings, tested

The template ships this workflow at `strength_model` **1.2** and sampler **`euler_ancestral_cfg_pp`**
— unique among the six, and suspicious, since a `_cfg_pp` sampler is normally only meaningful away
from `cfg 1.0`, which this template runs at. Both were A/B'd at a fixed seed:

| variant | result |
|---|---|
| shipped: strength 1.2, `euler_ancestral_cfg_pp` | all three elements carried |
| strength **1.0**, `euler_ancestral_cfg_pp` | all three elements carried (17.5 dB vs shipped — a different image, same ingredients) |
| strength 1.2, **`euler_ancestral`** | all three elements carried (17.8 dB vs shipped) |

So **neither shipped oddity is load-bearing for whether the ingredients transfer.** Both variants
work; they reroll composition the way a seed change would. The question of whether 1.2 or `_cfg_pp`
gives *better* results is an aesthetic one and was not judged here — that is a sampling agent's job,
not a ratification one.

---

## Inputs and tuning knobs

| knob | flag | default | notes |
|---|---|---|---|
| **the sheet** | `--image` | `iclora_sheet_960x544.png` | Dominant, and the most craft-dependent input in the set. Each element must be legible at its share of the frame (320x544 here). **Its aspect ratio becomes the video's.** Avoid text — it comes back as garbled lettering. |
| **`prompt`** | positional | — | Name elements by their position on the sheet. Audio is generated — describe it. |
| `seed` | `--seed` | — | Single stage. |
| `--lora-strength` | | 1.2 | Template value. 1.0 also works (see above). |
| `--sampler` | | `euler_ancestral_cfg_pp` | Template value. `euler_ancestral` also works. |
| `--length` | | 121 | The template defaults to 241 (10 s); this builder defaults to 121 to keep runs cheap. `length % 8 == 1`, cap 1000. **241 untested on this workflow.** |
| `--guide-strength` | | 1.0 | **Untested.** |
| `--short-side` | | 544 | Keep at the sheet's own short side so the resizes stay no-ops. |
| `cfg` / `negative` | | 1.0 / `""` | Negative is **inert at cfg 1.0**. |

---

## Known-unverified

- **Whether three elements is the limit.** Three transferred reliably. Four or more, or two
  similar subjects that could be confused, is untested.
- **People as ingredients.** Every subject on the verified sheet is a non-person (animal, machine,
  landscape) — chosen deliberately, since this workflow carries sheet elements into the output and
  a person's likeness is not cleared by the source's licence. Character consistency, the headline
  use case, is therefore **the thing this ratification did not test**.
- **Whether the positional phrasing matters.** The prompt names each element by its third and it
  worked; a prompt that just names the objects was never tried.
- **`--length 241`**, `--guide-strength`, `--enhance` — wired, never run.
- **Audio.** 48 kHz stereo AAC, −30.6 to −35.6 dB, non-silent. Nobody has listened to it.
