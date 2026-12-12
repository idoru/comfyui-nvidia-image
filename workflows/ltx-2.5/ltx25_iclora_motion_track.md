# LTX-2.5 IC-LoRA — Motion-Track (drawn tracks drive the motion)

**File:** `ltx25_iclora_motion_track.json` (API format, 34 nodes, single stage)
**Status:** ratified — 3 consecutive successes at 3 seeds, 0 failures. Control efficacy
**demonstrated on the horizontal axis and honestly partial** — see below.
**Derived from:** `LTX-2.5_ICLoRA_Motion_Track_Distilled.json`, flattened by `flatten.py`.

Takes one still plus hand-drawn sparse motion tracks, renders the tracks into a guide video
(`LTXVDrawTracks` — moving dots with age-coloured trails), and injects that as the IC-LoRA guide so
the generated motion follows the drawn paths. The still is *also* the opening frame
(`LTXVImgToVideoInplace`, strength 0.7).

It **saves the rendered track guide as a second video**, which is a free explanatory panel and the
cheapest possible feedback loop.

---

## Requirements

Everything in [`ltx25_t2v_single_stage.md`](ltx25_t2v_single_stage.md#requirements), plus
`ltx-2.3-22b-ic-lora-motion-track-control-ref0.5.safetensors` in `loras`.

`reference_downscale_factor` is **2** → resize grid of **64**. The still must have both dimensions
multiples of 64 or the resize floors them. **The still's size becomes the output size.** Prepared
at 1024x576.

Audio is **generated**, not sourced — describe the sound in the prompt.

### Authoring tracks headlessly

The template expects the browser-based LTX Sparse Track Editor. `assets/make_tracks.py` writes the
same JSON: a list of splines, each a list of `{"x","y"}` **control** points (not per-frame
positions) in the resized still's pixel space. The node re-interpolates with a Catmull-Rom spline
to exactly `points_to_sample` points, and the builder pins `points_to_sample == --length` so every
frame gets a position. Presets: `sweep_lr`, `sweep_rl`, `rise`, `orbit`, `push_in`, `two_apart`,
`static`.

```bash
python3 assets/make_tracks.py sweep_lr --width 1024 --height 576 -o assets/tracks_sweep_1024x576.json
```

**The coordinate space is confirmed.** A pruned 11-node graph
(`LoadImage → resize → LTXVSparseTrackEditor → LTXVDrawTracks → SaveVideo`) renders the guide in
**3 s with no diffusion at all**, and the dot lands exactly where the JSON says: frame 0 at
(82, 357), frame 120 at (942, 259) in a 1024x576 frame. Render this before spending a generation;
it is the cheapest check in the whole IC-LoRA set.

---

## Usage

```bash
export COMFY=http://127.0.0.1:8188
cd workflows/ltx-2.5
./run_motion_track.sh "The great wave surges from left to right across the frame, spray lifting \
off the crest, the boats rising and falling on the swell. Sound of rushing water." 7107
./verify.sh ../../output/video/LTX25_motion_track_s7107_00001_.mp4
```

Two outputs are written: the generation, and `..._tracks_00001_.mp4`, the rendered guide.

### Measured cost

| | wall-clock | peak VRAM | min host RAM free |
|---|---|---|---|
| **1024x576, 121 frames** | **26–52 s** | 75.5 GiB | 1857 MiB |
| track guide alone (no diffusion) | 3 s | — | — |

---

## Control efficacy — the evidence, including what failed

The test: for each frame compute `|frame(t) − frame(t−1)|`, take the intensity-weighted **centroid**
of that difference image — "where in the frame is the motion" — and correlate its trajectory
against the drawn track's own trajectory (`control_checks/centroid.py`).

Controls: the **same still, same prompt, same seed** through (a) the ratified i2v workflow with no
tracks at all, and (b) this workflow with the track *reversed*.

| run | *r* of motion-centroid **x** vs the left→right track |
|---|---|
| tracks L→R, seed 7107 | **+0.990** |
| tracks L→R, seed 7117 | **+0.995** |
| tracks L→R, seed 7127 | **+0.996** |
| i2v baseline, **no tracks** | +0.398 |
| this workflow, **reversed** (R→L) tracks | +0.279 |

All three seeds put the motion where the track asked for it, essentially perfectly, while the
no-track baseline on the identical still and prompt does not. That is a real, reproducible control
effect.

**Two honest caveats.**

1. **The reversed track did not reverse the motion.** The R→L run scored −0.279 against its *own*
   track — it still drifted weakly left-to-right. So the track reliably concentrates motion along
   the drawn path when that agrees with the scene's own tendency, but it did not force motion
   against the grain on this asset. Whether that is a property of the LoRA, of `guide-strength`, or
   of a Hokusai wave whose composition strongly implies one direction, was not established.
2. **The vertical axis is inconclusive.** Every run, including the no-track baseline, shares a
   strong common vertical drift, so `r_y` was between −0.62 and −1.00 for *everything* — the metric
   cannot separate signal from that drift. A `rise` track was run and could not be scored
   meaningfully.

Visually, all runs animate the print into a moving wave, and distinguishing "followed the track"
by eye is genuinely hard. **The quantitative x-axis result is the claim; the visual is not.**

---

## Inputs and tuning knobs

| knob | flag | default | notes |
|---|---|---|---|
| **track geometry** | `--tracks` | `assets/tracks_sweep_1024x576.json` | Dominant. Author with `make_tracks.py`; verify with the 3 s guide render before generating. |
| **still** | `--image` | `iclora_track_1024x576.png` | Multiples of **64**. **Its size becomes the output size.** Also the opening frame. |
| **`prompt`** | positional | — | Audio is generated — describe it. |
| `--length` | | 121 | Also sets `points_to_sample`; the two must match. `length % 8 == 1`, cap 1000. |
| `--img-strength` | | 0.7 | `LTXVImgToVideoInplace` — how hard the still pins frame 0. **Untested away from 0.7.** |
| `--lora-strength` | | 1.0 | **Untested.** Given the Instant-Shave finding, do not assume tuned. |
| `--guide-strength` | | 1.0 | The obvious dial to try for the reversed-track failure. **Untested.** |
| `seed` | `--seed` | — | Single stage. Control fidelity was stable across three seeds (r 0.990–0.996). |
| `cfg` / `negative` | | 1.0 / `""` | Negative is **inert at cfg 1.0**. |

---

## Known-unverified

- **Whether a track can move motion against a scene's natural direction.** Measured once, and it
  did not. `--guide-strength` and `--lora-strength` are the untried levers.
- **Vertical and multi-spline tracks.** `rise` was run but could not be scored; `orbit`, `push_in`,
  `two_apart` and `static` have never been run at all. Whether more than one spline helps is
  unknown.
- **`--img-strength`, `--lora-strength`, `--guide-strength`, `--enhance`** — wired, never moved.
- **Audio quality.** 48 kHz stereo AAC, −15.9 to −23.9 dB, non-silent. This is the *loudest* audio
  of the six by ~10 dB. Nobody has listened to it.
- The still is a CC0 woodblock print with no people in it, which sidesteps the likeness question —
  this workflow carries its still into the output as frame 0.
