# P-H3-Image — text to image (up to 8 MP) and image edit

**File:** `p_h3_image_t2i.json` (API format, 2912x2912 / 8 steps / int8)
**Status:** ratified. 126 headless t2i runs plus 8 prompt-upsampler runs, 0 failures.
**Upstream:** [PrunaAI/P-H3-Image-Comfy](https://huggingface.co/PrunaAI/P-H3-Image-Comfy). ComfyUI supports it natively from 0.44.0.

> **ComfyUI 0.48.0 breaks the text conditioning** (found 2026-12-11). 0.48.0's `llama.py` reads explicit
> hidden-state taps before the final norm, so the last of the five taps the P-H3 text connector reads is
> unnormalized and the connector output is nearly the same vector for every prompt (per-token cosine 0.999
> between unrelated prompts; 0.6–0.8 with the fix). The graph still runs and the images look fine, but they ignore
> the prompt. Fixed upstream in Comfy-Org/ComfyUI#18368, released in 0.49.0; the image (0.49.2) has it.
> Do not run P-H3-Image on 0.48.x. Every result in this doc predates 0.48.0, except the three
> style prompts (`surreal_dreamscape`, `fantasy_citadel`, `scifi_orbital`), rendered on 0.48.0 with the fix patched in, at the same
> speed (1.5 / 5.5 / 12.5 s at 1 / 4 / 8 MP).

P-H3-Image is Pruna's image model built on the MiniMax-H3 stack. Its graph is native:

```
UNETLoader p-h3-image_int8_convrot -> MiniMaxH3SigmaShift 1.0/1.0 ---------------------> BasicGuider
CLIPLoader p-h3-image_text_encoder_int8_convrot (type minimax) -+
VAELoader  p-h3-image_vae_bf16 ---------------------------------+-> PH3ImageConditioning(prompt, w, h[, image_1..9])
ManualSigmas (8 fixed steps) + euler + RandomNoise -> SamplerCustomAdvanced -> VAEDecode -> SaveImage
```

There is no CFG and no negative prompt. Width and height must be multiples of 32. The model is native at
**~8 MP**: `build_workflow.size_8mp(w, h)` returns the recommended size for an aspect ratio
(1:1 2912², 16:9 3872x2176, 3:2 3552x2368, …).

**Prompt upsampler** (`--upsample`): a Qwen3.5-9B (`p-h3-image_prompt_upsampler_bf16`) runs through
`TextGenerate` first. It turns a short request into a full prompt, and the text ends up in history
node `22`. It costs about +3 s and +18 GiB peak.

**Edit**: pass `--edit-image` (as a ComfyUI input name). `image_1` is the picture being edited, and later
images serve as references. The output size is whatever `--width/--height` you give.

## Usage

```bash
python3 build_workflow.py --prompt "..." --seed 1 --width 3872 --height 2176 -o wf.json
python3 build_workflow.py --prompt "a robot" --seed 1 --upsample -o wf.json
python3 ../lib/comfy_client.py wf.json
```

Fetch the files with `scripts/fetch_models.sh --only ph3image`. The bf16 transformer and TE are in the `bf16` variant.

## Measured (RTX PRO 6000 Max-Q, warm, 21 prompts, server exec time)

| model | size | mean | cold | peak VRAM* |
|---|---|---|---|---|
| FLUX.3 Klein (int8, 16 steps) | ~1 MP | 2.38 s | 4.3 s | 15.0 GiB |
| Z-Image Turbo (int8, 8 steps) | ~1 MP | 1.88 s | 4.5 s | 19.8 GiB |
| Krea-2 Turbo (int8, 8 steps) | ~1 MP | 3.39 s | 6.1 s | 23.7 GiB |
| P-H3-Image | ~1 MP | **1.80 s** | 7.0 s | 34.1 GiB |
| P-H3-Image | 4 MP | 5.87 s | 10.3 s | 34.5 GiB |
| P-H3-Image | **8 MP (native)** | 13.4 s | 17.0 s | 34.9 GiB |
| P-H3-Image + upsampler | 8 MP | 16.1 s | 23.3 s | 52.9 GiB |

\* Whole card. Includes ~4.8 GiB held by an unrelated process on GPU 1.

## Quality

The comparison against the other three models is at `output/newmodels-compare/ph3.html`, served on :8092.

- **Strong on** photoreal scenes, graphic design and lettering. At 8 MP it is on par with Krea-2 Turbo
  and well ahead in resolution.
- **Weak on medium and style adherence.** Pixel art, impasto and low-poly come out as smoothed, photographic
  takes on the style. Klein and Krea-2 follow the medium better.
- **Don't run it at 1 MP.** It is fast there, but faces smear and detail is soft. It is built for 4–8 MP.
- The upsampler rescues terse requests that the raw model gets wrong (for example "a robot", "a market").
