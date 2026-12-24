# HyperFlow H3 Flash — few-step MiniMax-H3 (t2v / i2v / FLF2V, with audio)

**File:** `hyperflow_h3_flash_t2v.json` (API format, 864x480 / 124 frames / 6 steps)
**Status:** ratified. 52 headless runs across 5 configs, 0 failures, and every clip passes `../minimax-h3/verify.sh`.
**Upstream:** [VideoRebirthAI/hyperflow-h3-flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash), loaded through the
[ComfyUI-HyperFlow-Flash](https://github.com/Video-Rebirth/ComfyUI-HyperFlow-Flash) custom node (pinned in `snapshot.json`).

Flash is Video Rebirth's few-step distillation of H3's `fl2va` transformer: pruned (47 of 50 blocks),
low-rank factored, with a two-time (t, r) step. The graph is [MiniMax-H3 t2v](../minimax-h3/minimax_h3_t2v.md)
with the same text encoder, VAEs and `MiniMaxH3ImageToVideo` conditioner. Three things change:

| H3 | Flash |
|---|---|
| `UNETLoader` → `minimax_h3_fl2va_pruned_int8_convrot` | `HyperFlowGGUFLoader` → `minimax_h3_fl2va_hyperflow_flash_14b-Q8_0.gguf` |
| `BasicScheduler` 20 steps | `HyperFlowSigmas` 4 / 6 / 8 steps (pre-shifted grid) |
| `res_multistep` | `euler` |

Neither graph uses CFG (both use `BasicGuider`). i2v and FLF2V work exactly as in H3: pass
`--first-frame` and/or `--last-frame`.

## Usage

```bash
python3 build_workflow.py --prompt "..." --seed 1 --width 864 --height 480 --steps 6 -o wf.json
python3 ../lib/comfy_client.py wf.json        # prints exec time, peak VRAM, output path
../minimax-h3/verify.sh <output.mp4>
```

`--quant` picks the GGUF; only `Q8_0` and `Q4_K_M` are fetched (`scripts/fetch_models.sh --only hyperflow`).
`--weights-in auto` (the default) keeps weights on disk-mmap. Host RAM is only 31 GiB, so keep it that way.

## Measured (RTX PRO 6000 Max-Q, warm, server exec time)

| config | t2v 864x480 (7 scenes) | i2v / FLF2V 704x576 | 1344x768 (3 scenes) | peak VRAM* |
|---|---|---|---|---|
| H3 (20 steps) | 63.7 s | 68.9 s | 248.9 s | 50.3 GiB |
| Flash 8 steps | 33.7 s | 36.0 s | — | — |
| **Flash 6 steps** | **27.0 s (2.36×)** | 28.7 s | **88.1 s (2.83×)** | 46.2 GiB |
| Flash 4 steps | 20.2 s (3.15×) | 21.5 s | — | — |
| Flash 6 · Q4_K_M | 27.7 s | 29.4 s | — | 38.2 GiB |

\* Whole card. Includes ~4.8 GiB held by an unrelated process on GPU 1.

**Per step, Flash is slower than H3** (3.35 vs 2.85 s/it at 864x480). The GGUF weights are dequantized
inside every matmul, while H3's int8_convrot uses INT8 tensor cores. The entire speedup comes from the
step count. Q4_K_M is not faster; it only saves VRAM.

## Quality

The side-by-side comparison is at `output/newmodels-compare/hyperflow.html`, served on :8092.

- Most clips land in the same quality class as H3: correct scene, people, lighting and audio.
  Composition per seed is the same at 4, 6 and 8 steps, and 4 steps is hard to tell from 8.
- **Weaker on directed action and camera.** Flash never performs the wok toss, and on the i2v
  push-in it barely moves the camera. Fast subjects go slightly softer.
- Keyframe adherence (i2v / FLF2V) is ~1 dB PSNR under H3 (33.0–33.4 vs 33.7–34.3 dB).
  Visually the two are identical.
- Q4_K_M keeps the composition but drifts in fine detail.

**Use** Flash 6 for drafts and iteration (4 if speed matters most). Use H3 when the prompt asks for a
specific action or camera move.

## Style coverage: anime, surreal, fantasy, sci-fi (2026-12)

Four non-photographic prompts were added to `bench.py`'s `PROMPTS` (`anime`, `surreal`, `fantasy`, `scifi`), at
864x480 with the same seed, on ComfyUI 0.48.0. They are kept out of the timing table above. Warm times match
the realistic prompts: H3 63–65 s, Flash 8 / 6 / 4 34.5 / 27.4 / 20.6 s, Q4_K_M 28.9 s, original bf16 109 s.
(The first anime run of H3, Flash 6 and Q4_K_M includes a few seconds of model load.)

- Every config holds each style: cel-shaded anime with the train on the bridge, the goldfish over the desert, the
  rune arch lighting up, the starship lifting off in the rain.
- **Flash loses one prompt detail H3 keeps:** both H3 runs draw the *grand* piano the surreal prompt asks for;
  every Flash config draws an upright one.
- The Flash configs reframe the anime shot (a basket on the bike, a different road) and carve longer rune strings.

Upscaled versions of the Flash 6 clips are in `../image-upscale/image_upscale.md`.
