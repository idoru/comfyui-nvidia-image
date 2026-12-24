# Ideogram 4.6 dev — text-to-image and reference edits (native, ComfyUI 0.48.0)

`build_workflow.py` builds the graph (`ideogram()`); `suites.py` holds the experiments. The `in_*` stills
made here are the inputs of the BiRefNet, Ming layers, PAN2, Wan-Animate-2 and Direct3D-V3 suites, so run
this suite first: `run.py` resolves those dependencies by job key from the results files.

## Recipe

`UNETLoader` int8 → `Ideogram4Scheduler`(12, mu 1.25, std 2.25, alpha 0.25) → euler, `BasicGuider` (no CFG).
`CLIPLoader` type `ideogram4`. Magic Prompt: `LoraLoader` strength_model 0 / strength_clip 1 on qwen3-vl 8B →
`Ideogram46MagicPrompt`. Edits: `ReferenceMultiLatent` (output 2 is the latent) and `Ideogram46Snapback`.

## Results (RTX PRO 6000 Max-Q, int8_convrot, median server-side time)

| experiment | time | finding |
|---|---|---|
| Magic Prompt on / off / bf16 on the same caption | 14.1 / 6.0 / 12.0 s | Excellent lettering. Magic Prompt makes richer layouts. int8 misprinted one price (3.95 for 2.95) that bf16 rendered correctly. |
| `color_palette` | 3.8 s | Weak when the caption's text already names the colours; it only shifts the backdrop. |
| 5-step edit chain | 12.6 s/step | Identity holds. Lettering edit perfect; relight ignored; cleanup partial; over-sharpening builds up. 1 of 4 seeds ignored a "make it clay" edit. |
| on the 21-prompt grid (~1 MP, `ph3` suite in ../p-h3-image) | 3.4 s | Competitive with P-H3 / Z-Image. |

The ComfyUI-Ideogram4 custom nodes in the image (an Ideogram 4.0 wrapper that forces a torch repin) are
possibly redundant now that core covers 4.6; they were left in place.

## Running it

```bash
scripts/fetch_models.sh --only ideogram46          # from the repo root
python3 workflows/run.py ideogram               # resumable; --only REGEX, --force, --cold
python3 workflows/smoke.py --only ideogram           # the one-job smoke test
```
