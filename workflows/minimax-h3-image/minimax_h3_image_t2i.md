# MiniMax-H3-Image — text to image (up to ~16 MP)

**File:** `minimax_h3_image_t2i.json` (API format, 4096x4096 / 6 steps / int8)
**Status:** ratified for text to image. 63 headless runs (21 prompts × 1 / 4 / 16 MP), 0 failures. Image editing is not wired here.
**Upstream:** [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), ComfyUI repack
[Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image). ComfyUI supports it natively from **0.45.0**
(`MiniMaxH3ImageConditioning`), with template pack 0.11.104+.

It is a 33.1B DiT: the H3 architecture without the audio branch, with the MiniMax-H3 text encoder unchanged.
The graph is flattened from the `image_minimax_h3_image_t2i` template, with the prompt expander off as shipped:

```
UNETLoader minimax_h3_image_pruned_int8_convrot ------------------------------------------> KSampler
CLIPLoader qwen3vl_32b_minimax_h3_int8_convrot (type minimax) -+                            6 steps, cfg 1,
VAELoader  minimax_h3_image_vae_fp16 --------------------------+-> MiniMaxH3ImageConditioning   euler / simple
                                       (prompt, w, h) -> positive ---------------------------> + ConditioningZeroOut (negative)
                                                         latent -----------------------------> -> VAEDecode -> SaveImage
```

There is no sigma-shift node, no CFG and no negative prompt. Width and height must be multiples of 32. The card
gives a working range of ~4–20 MP and the best results at ~16 MP. `build_workflow.size_16mp(w, h)` returns the card's size
for an aspect ratio (1:1 4096², 4:3 4736x3552, 3:2 5024x3360, 16:9 5472x3072, 21:9 6272x2688) or scales to the same area.

The model expects a **detailed English description of the whole image**. The templates' optional expander
(`qwen3.5_9b_w4a8_gptq` through `TextGenerateV2`, which returns JSON with `expanded_caption` and `aspect_ratio`) is not
wired into `build_workflow.py`. Use the template in the UI when you want it.

## Usage

```bash
python3 build_workflow.py --prompt "..." --seed 1 --width 5472 --height 3072 -o wf.json
LANE=1 python3 ../lib/comfy_client.py wf.json
# comparison bench (resumes; results in output/newmodels/h3img/results.json)
COMFY=http://127.0.0.1:8189 HOST_OUT=$PWD/../../output-1 GPU_INDEX=0 python3 bench.py
```

Fetch the files with `scripts/fetch_models.sh --only h3image`; the `--bf16` variant adds the bf16 and w4a8 DiTs and the nvfp4 encoder.

## Measured (RTX PRO 6000 Blackwell Max-Q, ComfyUI 0.45.0, warm, 21 prompts, server exec time)

| size | mean | per MP | cold | peak VRAM (whole card) |
|---|---|---|---|---|
| ~1 MP (the prompts' own sizes) | 1.85 s | 1.80 s/MP | 10.2 s | 46.8 GiB |
| ~4 MP (template default) | **4.39 s** | 1.10 s/MP | 12.1 s | 46.8 GiB |
| ~16.8 MP (card's size) | **19.5 s** | 1.16 s/MP | 25.6 s | 47.3 GiB |

Nothing else was on the card, so ~46 GiB is the model's own footprint: the 21 GB DiT plus the 27 GB Qwen3-VL-32B encoder, both resident.

## Quality

The side-by-side against P-H3-Image, FLUX.3 Klein, Z-Image Turbo and Krea-2 Turbo is `output/newmodels-compare/ph3.html` (:8092).

- **Keeps the medium.** Pixel art stays pixel art, impasto is thick, low-poly stays faceted and charcoal sits on toned paper.
  This is where P-H3-Image falls down.
- **Lettering** is reliable (posters, manga kanji) at 4 MP and above. At ~1 MP, below the card's floor, small text garbles.
- **Photoreal people** are on par with Krea-2 and P-H3-Image at 8 MP.
- At 16 MP some compositions widen the scene rather than adding detail to the subject. The woodblock print is flatter than Krea-2's.
