# ComfyUI NVIDIA Docker Image

A Docker image for [ComfyUI](https://github.com/comfyanonymous/ComfyUI) with recent model families,
~54 pinned custom nodes and SageAttention 2.2, plus [**verified headless workflows**](workflows/README.md)
for each model family. Run one ComfyUI instance, or one per GPU.

Developed and measured on RTX PRO 6000 Blackwell (`sm120`, 96 GB); timings in the docs come from there.

## What you can do with it

| | models |
|---|---|
| text / image → video | MiniMax-H3 (t2v, i2v, references), HyperFlow H3 Flash, pi-H3, LTX-2.5 (+ IC-LoRAs: control, outpaint, inpaint, motion tracks), PAN2 |
| video → video | Wan-Animate-2 motion transfer, LongCat-Video-Avatar talking heads, RelayVSR / SeedVR2 / Kandinsky VSR upscaling, Open-H3-Regenerate-2K |
| text → image, edits | P-H3-Image, MiniMax-H3-Image, Ideogram 4.6, Ming-Image (incl. RGBA layers) |
| image tools | SeedVR2, Kandinsky ImageSR, PiD and ESRGAN upscaling; BiRefNet v2 background removal; Comfy Tatami PBR materials |
| image → 3D | Hunyuan3D, TRELLIS.2 / Pixal3D, Direct3D-V3, UltraTex, TripoSplat |

Each family has a builder, a `run.sh` (prompt + seed → output path), a doc with the settings that
were verified, and a job in the smoke test. See [workflows/README.md](workflows/README.md).

## Quick start

Needs an NVIDIA driver, Docker with Compose, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
git clone https://github.com/idoru/comfyui-nvidia-image.git
cd comfyui-nvidia-image

make sm120                 # build the image (make help lists other targets)
cp .env.example .env       # optional: every setting has a default
make up                    # ComfyUI on http://localhost:8188

make models ARGS=--dry-run              # what would be downloaded, and the disk space
make models ARGS="--only ltx25,h3"      # or everything: make models
make validate                           # check every workflow against the server; runs nothing
make smoke                              # run every workflow once (about an hour)
```

`make validate` reports exactly which node or model file is missing for which workflow.
Gated Hugging Face repos need `hf auth login` (or `HF_TOKEN`) first.

Then generate something:

```bash
cd workflows/minimax-h3
./run.sh "A wide shot of a calm ocean wave rolling onto a sandy beach. Sound of surf." 111111
```

[AGENTS.md](AGENTS.md) is the same setup as a step-by-step checklist with a check after each step.

## Configuration

Host settings live in `.env` (git-ignored, documented in [`.env.example`](.env.example)). Compose,
the model downloader and the workflow scripts all read it.

| setting | default | |
|---|---|---|
| `COMFY_IMAGE` | `comfy-skcfi:sm120` | image to run |
| `COMFY_MODELS_DIR` | `./models` | models directory, e.g. on a big disk |
| `COMFY_MODELS_MOUNT` | (unset) | downloads refuse to run unless this mountpoint is mounted |
| `COMFY_GPU` / `COMFY_GPU_1` | `0` / `1` | GPU of lane 0 / lane 1 |
| `COMFY_OUTPUT_DIR`, `COMFY_USER_DIR` | `./output`, `./user` | lane 0's directories |
| `COMFY_OUTPUT_DIR_1`, `COMFY_INPUT_DIR_1`, `COMFY_USER_DIR_1` | `./output-1`, `./input-1`, `./user-1` | lane 1's |
| `COMFY_EXTRA_ARGS` / `COMFY_EXTRA_ARGS_1` | empty | extra ComfyUI flags per lane, e.g. `--lowvram` |
| `COMPOSE_PROFILES` | (unset) | `dual` starts lane 1 |

Ports and extra mounts go in a `compose.override.yaml` (git-ignored, merged automatically).

### Two GPUs

Lane 0 is `:8188`, lane 1 is `:8189`. They share the models directory and nothing else. Workflow
scripts pick a lane with `LANE=0|1`.

```bash
# .env: two cards, models on a separate disk
COMPOSE_PROFILES=dual
COMFY_MODELS_DIR=/mnt/bulk/comfy-models
COMFY_MODELS_MOUNT=/mnt/bulk
```

Host RAM, not VRAM, is usually the limit when switching between large model families: call
ComfyUI's `POST /free` with `{"unload_models": true, "free_memory": true}` between them.

### Models

`scripts/fetch_models.sh` (`make models`) downloads into one directory per release (`ltx-2.5/`,
`pan2/`, ...); [`extra_model_paths.yaml`](extra_model_paths.yaml) maps those onto ComfyUI's
categories.

### SageAttention

Compiled in but not enabled globally, because it makes some nodes output black images. Turn it on
per workflow with an attention node, or for everything with `COMFY_EXTRA_ARGS=--use-sage-attention`.

## Without Compose

```bash
mkdir -p models output user
docker run --gpus '"device=0"' --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 -p 8188:8188 \
  -v ./models:/home/ubuntu/ComfyUI/models \
  -v ./output:/home/ubuntu/ComfyUI/output \
  -v ./user:/home/ubuntu/ComfyUI/user \
  -v ./extra_model_paths.yaml:/home/ubuntu/ComfyUI/extra_model_paths.yaml:ro \
  comfy-skcfi:sm120
```

ComfyUI runs as uid 1000 in the container; `chown 1000:1000` the mounted directories if needed.

## Contributing

Custom nodes are pinned in `snapshot.json`, ComfyUI by `COMFYUI_VERSION` in the `Dockerfile`. How to
add nodes, bump pins and add workflows: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT for this repository. ComfyUI is GPL-3.0; custom nodes and the NVIDIA base images carry their own licenses.
