# Ming-Image 0.1 / 0.2 — design text-to-image and layer decomposition (native)

`build_workflow.py` builds both graphs (`ming_t2i()`, `ming_layers()`); `suites.py` holds two suites: `ming`
(t2i) and `layers` (decompositions of the model card's samples and of designs made by the `ideogram` and `ming`
suites). `layer_metrics.py` turns the layer outputs into web assets and PSNR figures; it needs Pillow and
numpy, so run it inside the image:

```bash
docker run --rm --entrypoint /home/ubuntu/venv/bin/python -v $PWD:/r comfy-skcfi:sm120 \
    /r/workflows/ming-image/layer_metrics.py
```

The model card's samples are fetched from github.com/inclusionAI/Ming-Image (MIT) into `assets/fetched/`.

## Recipes

| model | graph | notes |
|---|---|---|
| Ming Design | `ModelAttentionBackend` comfy kitchen → `ModelSamplingFlux`(1.15, 0.5) → 12 steps euler, CFG 1, 2048² | `CLIPLoader` type `qwen_image`; RGBA output needs the prefix "RGBA, 4-channel, transparent background" |
| Ming Design-Layer | `TextEncodeMingImageEdit` (pos = spec, neg = "") → `EmptyQwenImageLayeredLatentImage`(N) → CFG 2.0, 12 steps → `LatentCutToBatch`(t, 1) → `VAEDecode` | N+1 RGBA frames, in this order: model's composite, layer 1 (front) … N (background). About 1 MP working size. No template; follows the model card. |

## Results (RTX PRO 6000 Max-Q, int8_convrot)

| experiment | time | finding |
|---|---|---|
| Design 0.1 / 0.2 (2048²) | 17.6 / 16.9 s | UI and infographic text exact; real RGBA. 0.1's sticker grew extra limbs. |
| Design-Layer | ≈58 s | Card samples are close to the published splits. Layer count is controllable. Bbox mode works on photos (3 of 4 objects). Own design specs get merged (0.2) or opaque layers (0.1). Rigging gives 11 usable parts. |
| 0.2 on the 21-prompt grid (~1 MP) | 2.8 s | Competitive with P-H3 / Z-Image; the more photographic of the two new models. |

## Running it

```bash
scripts/fetch_models.sh --only ming          # from the repo root
python3 workflows/run.py ming               # resumable; --only REGEX, --force, --cold
python3 workflows/run.py layers                      # needs the ideogram and ming suites first
python3 workflows/smoke.py --only ming-image           # the one-job smoke test
```
