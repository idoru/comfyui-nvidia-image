# Image upscaling — RelayVSR, SeedVR2, Kandinsky SR 2.0, PiD vs ESRGAN / lanczos

**Files:** `build_workflow.py` (one builder per method), `bench.py` (upscale + score a still set),
`build_video_workflow.py` + `video_bench.py` (SeedVR2 vs RelayVSR vs Kandinsky VSR 2.0 on video).
**Status:** all methods run headless on ComfyUI 0.45.0 native nodes. 9 stills × (x4: 15 configs, x2: 7 configs).
**Models:** `scripts/fetch_models.sh --only seedvr2,pid,esrgan,relayvsr,k6vsr,imagesr`.
Kandinsky methods were added on ComfyUI 0.45.0 (image `sm120-0.45.0`) with the registry nodes
`kandinsky-imagesr` 0.1.2 and `kandinsky6-sr` 0.1.4, both baked into the image since the 0.47.0 rebuild.

| method | what it is | factor | input |
|---|---|---|---|
| `relayvsr_x2/_x4` | [RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR), a Wan-based 1-step *video* SR. A still goes in as a 1-frame clip. | fixed 2 / 4 | any image |
| `seedvr2_3b/_7b/_7b_sharp` | [SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2) 1-step restoration + upscale (int8_convrot) | any | any image |
| `pid_{flux1,flux2,qwenimage}_4step` | [PiD 1.5](https://huggingface.co/Comfy-Org/PixelDiT): pixel-space decoder, *latent → 4x pixels* | fixed 4 | VAE-encoded image or a sampler's latent |
| `esrgan` | RealESRGAN_x4plus (resized with area for x2) | 4 (2) | any image |
| `k6imagesr_c0`…`_c8` | [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0), 1-step DiT on the FLUX.1 VAE, BF16 Diffusers bundle loaded from its local directory. The suffix is `creativity` (start time; 4 = default). | 1 / 2 / 4 | any image |

## How it was measured

Nine stills: 4 public-domain photos/scans (engraving, Mars panorama, Sarychev ash plume, another photo), Van
Gogh's *Sunflowers*, and 4 MiniMax-H3-Image 16 MP renders (portrait, crowd, Art Deco poster, ceramics flat-lay).
Each was centre-cropped to a 2048² (1536² for one) ground truth, area-downscaled by 4 or 2, and upscaled back.
PSNR/SSIM are full-reference against the ground truth. Times are warm server-side execution on GPU 1; peak VRAM
is the whole card.

**Read PSNR as faithfulness, not quality.** SeedVR2 and RelayVSR treat a clean input as degraded and re-synthesise
it, low frequencies included: their output, downscaled back, sits only ~28 dB from the very input they were given
(lanczos: 45 dB). No method was misaligned (best PSNR at zero offset) or colour-shifted (global means within 1–3
levels). So the generative methods rank *below* lanczos here by construction. Judge them on the crops.

| x4 (512 → 2048) | PSNR | SSIM | warm | VRAM |
|---|---|---|---|---|
| lanczos | 27.85 | 0.748 | 0.3–1 s | — |
| ESRGAN x4plus | 26.02 | 0.687 | 0.9 s | 10.7 GiB |
| RelayVSR x4 | 24.84 | 0.695 | **0.8 s** | 11.3 GiB |
| SeedVR2 3B | 23.82 | 0.625 | 1.8 s | 10.7 GiB |
| SeedVR2 7B | 25.20 | 0.673 | 2.2 s | 15.4 GiB |
| SeedVR2 7B sharp | 25.05 | 0.671 | 2.1 s | 15.4 GiB |
| PiD flux1 4-step | 22.85 | 0.552 | 1.7 s | 14.1 GiB |
| PiD flux2 4-step | 22.08 | 0.565 | 1.7 s | 14.1 GiB |
| PiD qwen-image 4-step | 21.71 | 0.486 | 1.8 s | 14.4 GiB |
| Kandinsky ImageSR 2.0, creativity 4 | 24.41 | 0.616 | 4.8 s | 17.2 GiB |
| **Kandinsky ImageSR 2.0, creativity 0** | **25.69** | 0.667 | 4.8 s | 17.2 GiB |

| x2 (1024 → 2048) | PSNR | SSIM | warm |
|---|---|---|---|
| lanczos | 33.56 | 0.922 | 0.8 s |
| ESRGAN (x4 then area ½) | 28.10 | 0.814 | 2.3 s |
| RelayVSR x2 | 24.02 | 0.751 | 1.0 s |
| SeedVR2 3B / 7B / 7B sharp | 23.91 / 25.47 / 26.34 | 0.662 / 0.722 / 0.772 | 2.0 / 2.2 / 2.3 s |
| Kandinsky ImageSR 2.0, creativity 4 / 0 | 26.59 / **30.37** | 0.768 / **0.867** | 4.8 s |

First-use model load adds 2–20 s (SeedVR2 3B cold: 19.5 s).

## Quality (by eye, 1:1 crops)

- **Kandinsky ImageSR 2.0** (added later) is the best all-rounder. At creativity 4 its portrait detail (pores,
  stubble, grey hairs) matches SeedVR2 7B-sharp, with a little more contrast. It draws flat graphics and lettering
  (the Art Deco poster) cleaner than anything else, but smooths away print grain. Creativity 0 keeps closer to the
  ground truth and is the most faithful generative method at both factors. It is about 2x slower than SeedVR2
  (4.8 s per 2048² output, ~12 s for the first image with model load).

- **SeedVR2 7B and 7B-sharp are the best-looking** on photos and paintings. They produce real skin pores, stubble,
  freckles and individual grey hairs on the portrait. On *Sunflowers* they keep Van Gogh's brush strokes. 7B-sharp
  is the most faithful at x2 (highest PSNR/SSIM of any generative method).
- **SeedVR2 3B** is similar but noisier: it peppers skin with dark dots and over-strokes the painting.
- **RelayVSR** is the fastest generative option and sharp, but on stills it shows the **crackle failure** noted in
  `../relayvsr/relayvsr.md`. It turns skin into a dry-mud texture and paint into cracked glaze, and it redraws the
  fine hatching of an engraving rather than sharpening it (−10 dB vs lanczos at x2). Use it for video, where it
  was trained, not for stills.
- **PiD** is a *decoder*, not a restorer. Fed a VAE-encoded image, it gives clean, plausible 4x detail (soft,
  natural skin; no crackle), but it inherits the VAE's encode loss. Its natural use is decoding a generator's
  latent straight to 4K: Z-Image/Flux1 latents → `flux1`, FLUX.2/Klein → `flux2`, Qwen-Image → `qwenimage`.
  **Use the `_4step` checkpoints.** The undistilled ones produce garbage at 4 steps (10–17 dB). At 30 euler steps
  they recover only to 17–22 dB at 4x the time. Their card documents only the distilled defaults.
- **ESRGAN** stays the waxy, posterised baseline. It is cheap, deterministic and good on flat graphics.

**Pick:** SeedVR2 7B-sharp for stills (about 2 s each at 4 MP output); PiD 4-step to decode your own generations
to 4K; RelayVSR for video only.

### Style stills: anime, surreal, fantasy, sci-fi (2026-12)

Four more ground truths, kept out of the tables above: 2048² centre crops of MiniMax-H3-Image 16 MP renders of the
`anime_cel`, `surreal_dreamscape`, `fantasy_citadel` and `scifi_orbital` prompts (`../p-h3-image/prompts.json`),
saved as `h3_anime_cel`, `h3_surreal`, `h3_fantasy`, `h3_scifi`. Same methods and settings, on GPU 0 (`--tag gpu0`).
Mean PSNR / SSIM over the four:

| method | x4 | x2 |
|---|---|---|
| lanczos | 29.38 / 0.866 | 35.57 / 0.960 |
| ESRGAN | 27.38 / 0.829 | 31.55 / 0.919 |
| RelayVSR | 26.34 / 0.808 | 25.25 / 0.814 |
| SeedVR2 3B / 7B / 7B sharp | 24.84 / **26.86** / 26.51 | 25.02 / 27.38 / 28.30 |
| Kandinsky ImageSR 2.0, creativity 4 / 0 | 25.13 / 26.69 | 28.70 / **32.74** |
| PiD 4-step flux1 / flux2 / qwenimage | 24.11 / 23.04 / 22.85 | — |

- **Same ranking as the photos, with one swap:** at x4, SeedVR2 7B edges Kandinsky creativity 0 here. Every
  method scores higher than on the photos, because the generated art has less fine texture to lose.
- **Anime cel:** ESRGAN flattens it into clean fills and drops the film grain, RelayVSR adds its crackle,
  SeedVR2 7B-sharp turns the grain into speckle, and Kandinsky creativity 4 keeps the grain closest to the
  ground truth. PiD smears fine structure (the shipyard's cables).

## Video: RelayVSR vs SeedVR2 vs Kandinsky VSR 2.0 (x2)

Three 864x480 clips (124–163 frames, from the HyperFlow runs), x2 to 1728x960, on GPU 0. `fidelity`: output
area-downscaled back vs the source (higher = more faithful). `flicker`: frame-to-frame change relative to a
lanczos upscale of the same clip (1.00 = no added shimmer). Raw rows: `video_results.json`.

| method | time per clip | VRAM | fidelity (cafe / fox / sarychev) | flicker (cafe / fox / sarychev) |
|---|---|---|---|---|
| **RelayVSR x2** | **5.6–6.6 s** | 6.6–9.5 GiB | 37.1 / 37.0 / 34.5 | **1.14 / 1.12** / 1.53 |
| SeedVR2 3B | 74–83 s | 18.3 GiB | 36.0 / 35.5 / 33.6 | 1.38 / 1.25 / 1.73 |
| **SeedVR2 7B** | 53–58 s | 24.9 GiB | **38.7 / 37.6 / 37.4** | 1.22 / 1.19 / **1.32** |
| SeedVR2 7B sharp | 54–58 s | 24.7 GiB | 38.2 / 37.1 / 36.2 | 1.30 / 1.20 / 1.46 |
| Kandinsky VSR 2.0 x2 (GPU 1) | 149–223 s | 44–58 GiB* | 35.4 / 33.0 / 31.9 | **0.92 / 1.03 / 1.14** |
| Kandinsky VSR 2.0 **x4** (GPU 1) | 502–586 s | 43.5–60.0 GiB* | (36.4 / 34.3 / 34.2)† | 0.97 / 1.04 / 1.26 |

\* Whole card, including ~5.5 GiB held by other processes on GPU 1; Kandinsky's own share is ~53–55 GiB at either
scale. † Not comparable with the x2 rows: the x4 output is averaged down 4x before scoring.

Kandinsky VSR is `k6vsr_x2` in `video_bench.py`, built by `build_video_workflow.k6vsr()` after the
node's template: latent-upscaler route, NABLA off. On the cafe clip, warm repeats took 186 s; `tiles_batch_size=4`
took 184 s, and NABLA sparse attention 171 s once compiled (36.7 dB from the dense output). The run is GPU-bound at
the card's 300 W limit: per tile it encodes with the 1.7B KVAE, runs the 3.7B latent upscaler and 2 DiT evaluations,
and decodes.

- **RelayVSR is about 10x faster** and has the least shimmer on ordinary footage. It stays the default for video.
- **SeedVR2 7B is the most faithful**, and the steadiest on the hard clip (a volcanic plume with fine
  turbulence). It keeps defocused backgrounds soft where RelayVSR sharpens everything.
- SeedVR2 3B is *slower* than 7B here (74–83 s vs 53–58 s) and worse on both metrics. Skip it for video.
- **Kandinsky VSR 2.0 is the steadiest** (lowest flicker on every clip, below lanczos on the cafe) and the most
  conservative: softest of the generative outputs, defocused backgrounds stay soft. It is also the slowest (~3x
  SeedVR2 7B, ~30x RelayVSR) and the least faithful by PSNR. Its trained use is bigger jumps (SD → 2K at x2.25 / x4);
  this x2 of already-clean generated footage plays to RelayVSR's and SeedVR2's strengths.
- **Kandinsky VSR 2.0 at x4** (`k6vsr_x4`; 3456x1920, sarychev 2816x2304) takes 8.5–10 min per 5-second clip, about
  2.9x its x2 time. It adds real detail (fur strands, whiskers), not a sharpened x2.
- **Kandinsky host memory.** VRAM does not grow with scale (it tiles). Host RAM does: finished frames accumulate on
  the host through the run, and the final assembly adds ~20 GiB at once. Measured once a second on a 62 GiB host
  (2026-12-11; models freed on both servers first):

  | run | ComfyUI RSS peak | host RAM in use, peak | between runs (RSS) |
  |---|---|---|---|
  | x2, cafe (on the 30 GiB host) | 19.3 GiB† | 26.9 GiB, +3.2 GiB swap | ~12 GiB |
  | x4, fox → sarychev → cafe, back to back | 41.9 / 42.1 / 43.0 GiB | 50.1 / 49.5 / 50.6 GiB | 18.5 / 18.4 / 18.6 GiB |

  † container cgroup, incl. page cache. Same peak on every x4 run and a flat floor between them: no leak. The ~19 GiB
  held between runs is the cached model plus the last output's frames, which ComfyUI frees when the next prompt
  starts. Plan on a 64 GB host and one x4 job at a time; two at once (one per server) would need ~90 GiB.
- **4K (3840x2160) from 864x480** (fox clip, GPU 1, 2026-12-17, ComfyUI 0.49.2). The node has no 4K target
  (`target_resolution` goes up to `2k`), so `video_bench.py` has two routes:

  | method | route | time | fidelity | flicker | host RAM |
  |---|---|---|---|---|---|
  | `k6vsr_4k` | lanczos to 960x540, then x4 | **842 s** | 34.7 dB | 1.04 | RSS > 52 GiB; host full (59.7 / 62 GiB) + ~9 GiB swap |
  | `k6vsr_x4_lanczos4k` | the 3456x1920 x4 output, then lanczos (4 s) | 586 + 4 s | 34.4 dB | 1.05 | as x4 (RSS ~42 GiB) |

  At 1:1 they are hard to tell apart (the same fur strands and whiskers), so **use x4 and then lanczos**. The native
  route costs 1.44x the time for 1.25x the pixels. It also exhausted the 62 GiB host during final assembly: memory
  pressure killed the bench client and the logger, but the ComfyUI job completed, so its row was recorded
  afterwards from `/history` and the log. The VRAM peak was 61.5 GiB (whole card), like x4. Run it only on a
  ≥96 GB host, and alone.
- Frame-level differences at 1:1 are small on this clean, generated footage. SeedVR2 is a restoration model, so
  its advantage should grow on genuinely degraded input (compression, noise), which was not tested.
