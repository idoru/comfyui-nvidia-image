# Open-H3-Regenerate-2K: 1344x768 H3 draft → 2560x1440 (video, with the draft's audio)

**Files:** `build_workflow.py` (API builder, two stages), `bench.py` (comparison runs)
**Status:** ratified. 21 headless runs (6 drafts, 9 refines, 6 RelayVSR baselines), 0 failures, all pass
`../minimax-h3/verify.sh`.
**Upstream:** [Efficient-Large-Model/Open-H3-Regenerate-2K](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K)
(NVlabs; [code](https://github.com/NVlabs/Sana/tree/sol-engine/models/Open-H3-Regenerate-2K)). The LoRA is
[DrakenZA's ComfyUI repack](https://huggingface.co/DrakenZA/Open-H3-Regenerate-2K-ComfyUI)
(`open_h3_regenerate_2k_comfy_swiglu_fixed.safetensors`). The latent upscaler is NVlabs' file, loaded by core
ComfyUI (`LatentUpscaleModelLoader` → `MiniMaxH3LatentUpscaleWithModel`, #17412). No custom node is needed
beyond Spark-H3, which provides the latent cache nodes (its sparse-attention node fails on ComfyUI 0.48.0; the builder
now uses core `BlockSparseAttention` spark-attn, `--attn native`: 133–141 s, PSNR vs dense slightly higher than the node's;
see `../pi-h3/pi_h3.md`, "Spark-Attn"). Both Spark-H3 and the IC
variant's node pack (below) are built into the image.

## Graph

```
draft  : any H3 graph at 1344x768, 124 frames -> SaveMiniMaxH3AVLatentCache        (stage "draft")
refine : LoadMiniMaxH3AVLatentCache -> MiniMaxH3LatentUpscaleWithModel 2560x1440    (stage "refine")
         UNETLoader minimax_h3_fl2va_pruned_int8_convrot + LoraLoaderModelOnly (1.0)
         [-> MiniMaxH3SparkAttentionSM120 speed]
         ManualSigmas "0.909375, 0.857143, 0.666667, 0" -> euler, BasicGuider (CFG 1)
         MiniMaxH3ImageToVideo(prompt, 2560x1440) for the text conditioning
         VAEDecode (refined)  +  VAEDecodeAudio (cached draft latent)  -> CreateVideo 24 fps
```

ComfyUI's flow sampler starts from `σ₀·noise + (1−σ₀)·upscaled`, which is the reference's initial state. The
reference refines with fixed silence in the audio stream and writes video only. Here the audio stream rides
through the sampler and is then discarded: the output carries the draft's decoded audio.

**Base checkpoint.** The LoRA touches only attention and MLP linears (QKV, out, fc1/fc2 in the 50 blocks and the
token refiner). Comfy-Org's "pruned" checkpoints change only the AdaLN timestep projection, so the LoRA applies to
them too. On the fox clip, pruned int8 and the original bf16 agree to 41.4 dB (dense refine, same seed). The bf16
run needs the whole 96 GB card; pruned int8 peaks at 54–61 GiB.

**Not in the ComfyUI path:** the LMS Sharp AdaLN curve branches (no ComfyUI repack has them; the r128 repack's
metadata claims them, but its file has no such tensors), NVlabs' fast VAE decoder, and the SoL-Engine MXFP8 / CUDA
graph forward.

## Usage

```bash
scripts/fetch_models.sh --only regen2k      # 11 GiB: full-rank + r128 LoRA, latent upscaler
python3 build_workflow.py draft  --prompt "..." --seed 1 --name clip1 --source pi4 -o d.json
python3 build_workflow.py refine --prompt "..." --seed 1 --name clip1 --attn speed -o r.json
python3 ../lib/comfy_client.py d.json && python3 ../lib/comfy_client.py r.json
```

`--source` is `h3` (pruned int8, 20 steps), `pi2` or `pi4`. `--attn` is `dense`, `speed` (every step sparse) or
`fidelity`. `--base` and `--lora r128` are there for comparisons. `--steps 2` uses the reference's 2-step grid
(σ 0.7 → 0.494 → 0; untested here). Latent caches go to `output/newmodels/regen2k/latents/`.

## Measured (RTX PRO 6000 Max-Q, warm, server exec time, 5.2 s / 124-frame clips)

| stage | time per clip | peak VRAM* | PSNR vs draft (both at 2560x1440) |
|---|---|---|---|
| draft, H3 pruned int8 20 steps (1344x768) | 249.0 s | 47.8 GiB | — |
| draft, pi-H3 4 steps (1344x768) | 28.3 s | 51.0 GiB | — |
| RelayVSR ×2 (2688x1536) | 12.4 s | — | 34.9 dB |
| **Regenerate 2K, Spark-Attn speed** | **140.8 s** | 60.9 GiB | 23.6 dB |
| Regenerate 2K, dense | 390.4 s | 58.5 GiB | 24.6 dB |

\* Whole card.

Breakdown of the dense refine: ~10 s text encoding, upscale and setup, ~340 s for the 3 steps (attention over
~533k video tokens dominates), and 45 s VAE decode at 2560x1440. NVlabs' B200 reference refines in 71 s dense, so
this 300 W card is about 5× slower per step. Spark-Attn `fidelity` (first ~20 % of calls dense) took 221 s on the
fox clip and was 39.4 dB from dense, against 37.9 dB for `speed`.

**pi-H3 4-step draft + Spark refine = a 2560x1440 clip in 169 s,** faster than one native 1344x768 H3 clip (249 s).

## Quality

The side-by-side comparison is at `output/newmodels-compare/regen2k.html` (:8092), with same-window crops at 2K
scale.

- **It regenerates rather than upscales.** The fox gets photographic fur, the crosswalk's mushy crowd becomes
  individual people, and signs become legible. Backgrounds, signs, faces and flame shapes change. The grade goes
  slightly darker and cooler. Fast motion can resolve into a different pose: in the fox's dive, the hind legs blur
  away.
- **It repairs pi-H3 texture.** The 4-step draft's wavy, painted-looking fur comes back natural. RelayVSR only
  exaggerates it.
- Spark and dense look the same in the crops (30.6–37.9 dB apart; lowest on the rainy crosswalk).

**Use** pi-H3 4-step → Regenerate (Spark) as the fast route to 2K. Use RelayVSR when the draft's exact content
has to survive.

## Variants (2026-11-26)

`bench.py --only refine --refines regen_r128,regen_rkss576,regen_rkss64 --results results_lora.json` and
`bench.py --only ic --results results_ic.json` (one results file per server, so both GPUs can run at once).
Models: `scripts/fetch_models.sh --only regen2k,regen2kic`.

| variant | time per clip | peak VRAM* | PSNR vs draft | PSNR vs default refine |
|---|---|---|---|---|
| default: DrakenZA full LoRA, Spark speed | 140.8 s | 60.9 GiB | 23.6 dB | — |
| Rkss r576 (independent conversion) | 143.2 s | 60.1 GiB | 23.6 dB | identical frames |
| DrakenZA r128 | 144.0 s | 60.1 GiB | 23.6 dB | 34.2 dB |
| Rkss r64 (adaptive-rank SVD, 1.0 GB) | 142.1 s | 60.6 GiB | 23.6 dB | 34.2 dB |
| **IC**, up3, Spark speed | 360.4 s | 74.0 GiB | 31.7 dB | 24.0 dB |
| IC, up3, dense (H3 drafts) | 676.0 s | 71.3 GiB | 33.2 dB | 25.0 dB |

\* Whole card. Averages over the six drafts (three for dense).

- **The LoRA repacks agree.** Rkss's r576 and DrakenZA's full file give frame-identical output. The rank-reduced
  files sit 28–39 dB from it (lowest on the busy crosswalk) and look the same in crops. ComfyUI merges a LoRA into
  the weights before sampling, so rank changes disk size and load time only.
- **Open-H3-Regenerate-2K-IC** ([weights](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC),
  [ComfyUI conversion](https://huggingface.co/slmonker/Open-H3-Regenerate-2K-IC-ComfyUI),
  [nodes](https://github.com/slmonker/ComfyUI-OpenH3Regenerate2KIC)) feeds the draft to H3's Ref2VA transformer as
  `<Video 1>` and generates the 2K clip in context: `minimax_h3_ref2va_int8_convrot` + HyperFlow 8-step + LMS Sharp
  + the IC LoRA, the latent-upscaled draft noised to σ 0.835, three steps, the official silence latent pinned on
  the audio rows, the draft's audio muxed back. `build_ic()` in `build_workflow.py`; it takes the draft MP4, not the
  latent cache.
- **IC keeps the draft; the LoRA refine repaints it.** IC lands 8–10 dB closer to the draft on every clip. On the
  crosswalk it keeps the tram and the shopfronts that the LoRA refine turns into a bus and new signs; the fox keeps
  its pose. Its texture is softer than the LoRA refine's: real added detail, not a repaint.
- Spark-Attn on IC is near-lossless (43–46 dB from dense) at 1.9× the speed. The reference decodes with NVlabs'
  fast VAE; this uses the standard H3 VAE.
- **Pick:** the LoRA refine (any rank) to repair a weak draft; IC when faces, text or layout must survive and
  RelayVSR is too plain.
