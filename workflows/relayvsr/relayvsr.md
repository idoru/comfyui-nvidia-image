# RelayVSR — video super-resolution x2 / x4

**Files:** `relayvsr_x4.json` and `relayvsr_x2.json` (API format, 10 nodes)
**Status:** ratified. 8 source clips, 0 failures. Benchmarked against RealESRGAN_x4plus and ffmpeg lanczos.
**Upstream:** [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR). Native nodes are on ComfyUI master (#17511), and
**no release includes them yet**. The Dockerfile pins `COMFYUI_COMMIT=63e5bf59…` for this reason.

```
LoadVideo -> GetVideoComponents -+-> images ------------------------------+
UNETLoader relayvsr_xN ----------+-> RelayVSRConditioning -> KSampler -> VSRDecode(vae relayvsr_flash_vae_xN, samples, images, detail)
                                       (1 step, cfg 1, euler/simple)        -> CreateVideo(+ source audio) -> SaveVideo
```

Only every 15th frame is a keyframe that gets sampled. The Flash decoder propagates detail to the frames in between.
**The model and decoder factors must match** (`x2` with `x2`, `x4` with `x4`). `detail` (0–1+) scales how much
synthesized texture the decoder adds.

## Usage

```bash
# upload the clip to ComfyUI/input first (comfy_client.Comfy().upload(path))
python3 build_workflow.py --video clip.mp4 --factor 4 --fps 24 -o wf.json
python3 ../lib/comfy_client.py wf.json
python3 bench.py --only crosswalk_h3       # upscale + score against esrgan / lanczos
```

Fetch the files with `scripts/fetch_models.sh --only relayvsr` (x2 lightx2v int8, x4 int8, both fp32 Flash VAEs).

**Host RAM is the limit on this box (31 GiB).** Decoded frames live in system RAM as float32. x4 is fine up to
~864x576 sources (3456x1920 output). A 1344x768 source must use x2, because x4 would need ~25 GiB of frames.
For the same reason, RealESRGAN cannot be the HD baseline: it can only upscale x4 and resize afterwards.
Trying it pushed the host into memory pressure.

## Measured (RTX PRO 6000 Max-Q, warm, 124 frames)

| | RelayVSR | RealESRGAN x4plus | lanczos |
|---|---|---|---|
| 864x480 → 3456x1920 (x4) | **17.7–19.4 s** | 69–74 s | ~3 s (CPU) |
| 1344x768 → 2688x1536 (x2) | 12.0 s | — (host RAM) | — |
| peak VRAM* | 17.5 GiB (x4) / 14.5 GiB (x2) | 10.7 GiB | — |
| fidelity (downscaled PSNR) | 34.2–38.4 dB | 34.1–40.9 dB | 48–54 dB (adds nothing) |
| flicker vs source | 1.10–1.17× (1.66× on ash plume) | 1.04–1.43× | 1.00× |

\* Whole card. Includes ~4.8 GiB held by an unrelated process on GPU 1.

## Quality

Side-by-side 1:1 crops are at `output/newmodels-compare/relayvsr.html`, served on :8092.

- **Clearly the best of the three** on people and scenes. It produces real-looking hair strands, knit and denim
  texture, wet-pavement grain and legible shoes. ESRGAN makes skin waxy and posterizes reflections, and lanczos
  is soft. ffmpeg's `blurdetect` ranks ESRGAN "sharper" because it rewards hard edges, so trust the crops.
- **It hallucinates on stochastic texture.** On a volcanic ash plume it invents a cracked micro-texture that
  boils from frame to frame. For smoke, cloud and water, use x2 or lower `detail`.
- H3 and HyperFlow Flash sources upscale identically, so RelayVSR does not reveal a quality gap between them.
