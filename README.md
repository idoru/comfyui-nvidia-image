# ComfyUI NVIDIA Docker Image

A Docker image for [ComfyUI](https://github.com/comfyanonymous/ComfyUI) built per NVIDIA compute
capability, with ~54 pinned custom nodes, SageAttention 2.2 and the model families of recent ComfyUI
releases, plus a library of **verified headless workflows** ([`workflows/`](workflows/README.md)) and a
smoke test that runs every one of them to check a setup.

I got tired of setting up ComfyUI again and again on different machines, and wanted a simple way to
run several instances on a multi-GPU machine, so I wrote this.

## Tested hardware

- **Mostly tested on the RTX PRO 6000 Blackwell** (`sm120`, 96 GB): the image is developed, and the
  workflows were measured, on a workstation with two RTX PRO 6000 Blackwell Max-Q cards running one
  ComfyUI instance per card. Timings and VRAM figures in the docs come from there.
- **Historically also on RTX 3090s** (`sm86`, 24 GB; a 2x3090 box) and a GH200 (`sm90`). Older
  releases ran there; the current model set has not been re-checked on them, and the large video models
  need `--lowvram` (or do not fit) on 24 GB cards.
- **One GPU is the default and is fine.** Multiple GPUs are supported as *lanes*: one ComfyUI instance
  per GPU, sharing the model directory but each with its own input, output and user directories.

Other `sm*` targets in the table below build, but are untested. Reports welcome.

## Quick start

Prerequisites: an NVIDIA driver, Docker with the Compose plugin, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) (check:
`docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi`).

```bash
git clone https://github.com/idoru/comfyui-nvidia-image.git
cd comfyui-nvidia-image

make sm120                 # build the image for your GPU (see the table below)
cp .env.example .env       # optional: every setting has a default
make up                    # creates the host directories, then docker compose up -d
```

ComfyUI is then at http://localhost:8188. With no `.env`, everything lives in this directory
(`./models`, `./output`, `./user`, `./triton-cache`) and one instance runs on GPU 0 using
`comfy-skcfi:sm120`. Set `COMFY_IMAGE` in `.env` for another build, e.g. `comfy-skcfi:sm86`.

Then fetch models and check the setup:

```bash
make models ARGS=--dry-run              # what scripts/fetch_models.sh would download, and the disk space
make models ARGS="--only ltx25,h3"      # or everything: make models
make validate                           # every workflow, checked against the running server; runs nothing
make smoke                              # runs every workflow once (about an hour on an RTX PRO 6000)
```

`make validate` builds each workflow and checks it against the server's `/object_info`, which proves
that every node class exists and every model file is present in the right category directory. It
prints exactly which file is missing for which workflow. See [workflows/README.md](workflows/README.md).

[AGENTS.md](AGENTS.md) is the step-by-step setup checklist, written so a coding agent can follow it.

## Configuration

All host-specific settings live in `.env` (git-ignored). [`.env.example`](.env.example) documents
them; Docker Compose, `scripts/fetch_models.sh` and the workflow scripts all read it. Relative paths
are relative to the repo.

| setting | default | |
|---|---|---|
| `COMFY_IMAGE` | `comfy-skcfi:sm120` | image to run |
| `COMFY_MODELS_DIR` | `./models` | shared models directory, e.g. a big disk |
| `COMFY_MODELS_MOUNT` | (unset) | mountpoint the models dir must be on; downloads refuse to run when it is not mounted |
| `COMFY_GPU` / `COMFY_GPU_1` | `0` / `1` | host GPU of lane 0 / lane 1 |
| `COMFY_OUTPUT_DIR`, `COMFY_USER_DIR` | `./output`, `./user` | lane 0's directories |
| `COMFY_OUTPUT_DIR_1`, `COMFY_INPUT_DIR_1`, `COMFY_USER_DIR_1` | `./output-1`, `./input-1`, `./user-1` | lane 1's |
| `COMFY_EXTRA_ARGS` / `COMFY_EXTRA_ARGS_1` | empty | extra ComfyUI flags per lane, e.g. `--lowvram` |
| `COMFY_TRITON_CACHE_DIR` | `./triton-cache` | Triton JIT cache, shared |
| `COMPOSE_PROFILES` | (unset) | `dual` adds lane 1 |

For anything else (ports, extra mounts), put a `compose.override.yaml` next to `compose.yaml`; it is
git-ignored and merged automatically.

### Lanes (multiple GPUs)

`compose.yaml` defines two services:

| lane | service | port | GPU | output / input / user |
|---|---|---|---|---|
| 0 | `comfyui` | 8188 | `COMFY_GPU` (0) | `./output`, in-container, `./user` |
| 1 | `comfyui-1` | 8189 | `COMFY_GPU_1` (1) | `./output-1`, `./input-1`, `./user-1` |

Lane 1 only starts with `COMPOSE_PROFILES=dual`. The lanes share the models directory and the Triton
cache, and nothing else, so two jobs never overwrite each other's files. The workflow scripts pick a
lane with `LANE=0|1` (default 0) and derive the server URL, host output directory and GPU from `.env`;
`COMFY`, `HOST_OUT` and `GPU_INDEX` override them, for example to reach a server on another machine.

Lane 0's `input/` is inside the container, so uploads to it are lost when the container is
recreated. The workflow scripts upload what they use on every run, so this only matters for files you
upload by hand.

### Example: a 2x RTX PRO 6000 box with a separate model disk

```bash
# .env
COMPOSE_PROFILES=dual
COMFY_MODELS_DIR=/mnt/bulk/comfy-models
COMFY_MODELS_MOUNT=/mnt/bulk
COMFY_GPU=1           # lane 0 (:8188) on GPU 1
COMFY_GPU_1=0         # lane 1 (:8189) on GPU 0
```

That is the maintainer's setup. With 96 GB per card nothing needs `--lowvram`; host RAM is the
tighter limit when switching between large model families, so call ComfyUI's `POST /free` with
`{"unload_models": true, "free_memory": true}` between them.

### Example: 24 GB cards (RTX 3090 / 4090)

```bash
# .env
COMFY_IMAGE=comfy-skcfi:sm86          # sm89 for a 4090
COMFY_EXTRA_ARGS=--lowvram
```

Two 14B Wan 2.2 pipelines (one per card, `COMPOSE_PROFILES=dual`, `COMFY_EXTRA_ARGS_1=--lowvram`) ran
at 67 s/it each on a 2x3090 / 64 GB RAM machine in an earlier release.

### Models

ComfyUI scans `models/<category>/`. The models directory here is organised by release instead
(`ltx-2.5/`, `ming-image/`, `pan2/`, ...), and [`extra_model_paths.yaml`](extra_model_paths.yaml),
mounted into both lanes, maps those directories onto ComfyUI's categories.
[`scripts/fetch_models.sh`](scripts/fetch_models.sh) downloads the weights the workflows use (via
`hf download`) into that layout; `--dry-run` shows sizes and free space first, `--only GROUP` takes a
subset. Some repositories are gated: run `hf auth login` (or set `HF_TOKEN`) first. A file you already
have but whose size differs from upstream is kept unless you pass `--refresh`.

### Environment variables inside the container

- `PORT`: server port (default 8188)
- `COMFY_EXTRA_ARGS`: extra ComfyUI flags, appended to the default command
- `PYTORCH_CUDA_ALLOC_CONF`: default `expandable_segments:True`
- `CUDA_VISIBLE_DEVICES`: set by Compose's device reservation; leave it alone

The default command is `--enable-manager-legacy-ui --listen 0.0.0.0 --port ${PORT} ${COMFY_EXTRA_ARGS}`.
Memory flags are not baked in, since the right choice depends on the card and on how many lanes
share it.

## Supported GPUs

This image supports a wide range of NVIDIA GPUs with different compute capabilities:

### Current Generation (2024-2025)

| GPU Model | Architecture | Compute Capability | Docker Tag | Memory |
|-----------|--------------|-------------------|------------|---------|
| **RTX 50 Series (Blackwell)** |
| RTX 5090 | Blackwell | 12.0 | `sm120` | 32GB GDDR7 |
| RTX 5080 | Blackwell | 12.0 | `sm120` | 16GB GDDR7 |
| RTX 5070 Ti | Blackwell | 12.0 | `sm120` | 16GB GDDR7 |
| RTX 5070 | Blackwell | 12.0 | `sm120` | 12GB GDDR7 |
| **RTX 40 Series (Ada Lovelace)** |
| RTX 4090 | Ada Lovelace | 8.9 | `sm89` | 24GB GDDR6X |
| RTX 4080 | Ada Lovelace | 8.9 | `sm89` | 16GB GDDR6X |
| RTX 4070 Ti | Ada Lovelace | 8.9 | `sm89` | 12GB GDDR6X |
| RTX 4070 | Ada Lovelace | 8.9 | `sm89` | 12GB GDDR6 |
| RTX 4060 Ti | Ada Lovelace | 8.9 | `sm89` | 16GB/8GB GDDR6 |
| RTX 4060 | Ada Lovelace | 8.9 | `sm89` | 8GB GDDR6 |
| **RTX 30 Series (Ampere)** |
| RTX 3090 Ti | Ampere | 8.6 | `sm86` | 24GB GDDR6X |
| RTX 3090 | Ampere | 8.6 | `sm86` | 24GB GDDR6X |
| RTX 3080 Ti | Ampere | 8.6 | `sm86` | 12GB GDDR6X |
| RTX 3080 | Ampere | 8.6 | `sm86` | 12GB/10GB GDDR6X |
| RTX 3070 Ti | Ampere | 8.6 | `sm86` | 8GB GDDR6X |
| RTX 3070 | Ampere | 8.6 | `sm86` | 8GB GDDR6 |
| RTX 3060 Ti | Ampere | 8.6 | `sm86` | 8GB GDDR6 |
| RTX 3060 | Ampere | 8.6 | `sm86` | 12GB/8GB GDDR6 |

### Professional & Data Center GPUs

| GPU Model | Architecture | Compute Capability | Docker Tag | Memory |
|-----------|--------------|-------------------|------------|---------|
| **Blackwell Professional** |
| RTX PRO 6000 Blackwell (Workstation, Max-Q, Server Edition) | Blackwell | 12.0 | `sm120` | 96GB GDDR7 ECC |
| RTX PRO 5000 Blackwell | Blackwell | 12.0 | `sm120` | 48GB GDDR7 ECC |
| RTX PRO 4500 Blackwell | Blackwell | 12.0 | `sm120` | 32GB GDDR7 ECC |
| RTX PRO 4000 Blackwell | Blackwell | 12.0 | `sm120` | 24GB GDDR7 ECC |
| **Hopper Architecture** |
| H200 | Hopper | 9.0 | `sm90` | 141GB HBM3e |
| H100 SXM5 | Hopper | 9.0 | `sm90` | 80GB HBM3 |
| H100 PCIe | Hopper | 9.0 | `sm90` | 80GB HBM3 |
| GH200 | Hopper | 9.0 | `sm90` | 96GB HBM3 |
| **Ampere Data Center** |
| A100 SXM4 | Ampere | 8.0 | `sm80` | 80GB/40GB HBM2e |
| A100 PCIe | Ampere | 8.0 | `sm80` | 80GB/40GB HBM2e |
| A800 | Ampere | 8.0 | `sm80` | 80GB/40GB HBM2e |
| **Ada Lovelace Professional** |
| RTX 6000 Ada | Ada Lovelace | 8.9 | `sm89` | 48GB GDDR6 |
| RTX 5000 Ada | Ada Lovelace | 8.9 | `sm89` | 32GB GDDR6 |
| RTX 4500 Ada | Ada Lovelace | 8.9 | `sm89` | 24GB GDDR6 |
| RTX 4000 Ada | Ada Lovelace | 8.9 | `sm89` | 20GB GDDR6 |
| L40 | Ada Lovelace | 8.9 | `sm89` | 48GB GDDR6 |
| L4 | Ada Lovelace | 8.9 | `sm89` | 24GB GDDR6 |
| **Ampere Professional** |
| RTX A6000 | Ampere | 8.6 | `sm86` | 48GB GDDR6 |
| RTX A5000 | Ampere | 8.6 | `sm86` | 24GB GDDR6 |
| RTX A4000 | Ampere | 8.6 | `sm86` | 16GB GDDR6 |
| RTX A2000 | Ampere | 8.6 | `sm86` | 12GB GDDR6 |
| A40 | Ampere | 8.6 | `sm86` | 48GB GDDR6 |

Data center Blackwell (B200, GB200: compute capability 10.0) is not a build
target: the Makefile builds 8.0, 8.6, 8.9, 9.0 and 12.0.

### Legacy GPUs (Not Supported)

| GPU Model | Architecture | Compute Capability | Docker Tag | Notes |
|-----------|--------------|-------------------|------------|-------|
| **Turing** |
| RTX 2080 Ti | Turing | 7.5 | Not supported | Legacy |
| RTX 2080 | Turing | 7.5 | Not supported | Legacy |
| RTX 2070 | Turing | 7.5 | Not supported | Legacy |
| RTX 2060 | Turing | 7.5 | Not supported | Legacy |
| **Volta** |
| Tesla V100 | Volta | 7.0 | Not supported | Legacy |
| Titan V | Volta | 7.0 | Not supported | Legacy |

## Building

```bash
make sm86      # RTX 3090 etc. (8.6)
make sm89      # RTX 4090 etc. (8.9)
make sm120     # RTX 5090 / RTX PRO Blackwell (12.0)
make all       # every target
make help
```

Equivalent to `docker build --build-arg COMPUTE_CAPABILITY=8.6 -t comfy-skcfi:sm86 .`. Spark-H3 ships
prebuilt wheels only for 8.6, 8.9 and 12.0; on other targets the build skips it. `patches/` holds core
ComfyUI PRs not yet in the pinned release (currently LongCat-Video-Avatar, #17831), applied at build
time.

### Without Compose

```bash
mkdir -p models output user   # Docker would create missing ones as root
docker run --gpus '"device=0"' --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p 8188:8188 \
  -v ./models:/home/ubuntu/ComfyUI/models \
  -v ./output:/home/ubuntu/ComfyUI/output \
  -v ./user:/home/ubuntu/ComfyUI/user \
  -v ./extra_model_paths.yaml:/home/ubuntu/ComfyUI/extra_model_paths.yaml:ro \
  comfy-skcfi:sm120
```

ComfyUI runs as `ubuntu` (uid 1000) in the container. If your host user is not uid 1000,
`chown 1000:1000` the bind-mounted directories (`make dirs` warns when they are not).

## Custom Nodes

Custom nodes are pinned by commit hash in `snapshot.json` and installed at build
time via `comfy node restore-snapshot`. The image ships ~54 nodes, including:

- **ComfyUI-Manager**: Node manager and installer
- **ComfyUI-Advanced-ControlNet**: Advanced ControlNet implementations
- **ComfyUI-Image-Saver**: Enhanced image saving capabilities
- **ComfyUI-Impact-Pack**: Detailing and enhancement tools
- **ComfyUI-KJNodes**: Various utility nodes
- **ComfyUI-VideoHelperSuite**: Video processing tools
- **ComfyUI-WanVideoWrapper**, **ComfyUI-LTXVideo**: Video model wrappers
- **ComfyUI-Ideogram4** / **-Toolkit**: Ideogram 4 nodes
- **ComfyUI-Workflow-Models-Downloader**: Server-side model fetching from workflow metadata
- **comfyui-essentials**: Essential utility nodes

`snapshot.json` is the complete list. Open an issue or PR if you would like to
see a popular custom node added.

**ComfyUI-Manager is not in `snapshot.json`.** Since v4 it ships as the pip
package `comfyui_manager`, pinned by ComfyUI core's `manager_requirements.txt`
and installed by `comfy install`. That package is what `--enable-manager-legacy-ui`
drives. `cm-cli` also excludes itself from `restore-snapshot`, so a snapshot
entry for it would never be applied.

### Adding a node

Add an entry to `git_custom_nodes` in `snapshot.json` with the repo URL and the
commit hash you want pinned, then rebuild. Nodes needing more than
`requirements.txt` / `install.py` (post-install model fetches, upstream
patches) get an explicit step in the `Dockerfile`.

### Updating pinned nodes

```bash
make bump-dry   # show which nodes have moved, write nothing
make bump       # bump every pinned hash to upstream HEAD
```

`make bump` runs `scripts/bump_snapshot.py`, which resolves each repo's HEAD
with `git ls-remote`. Review the diff, rebuild, then commit `snapshot.json`.

## Runtime notes

### SageAttention

SageAttention 2.2 is compiled into the image but is deliberately **not** enabled
globally — it makes some nodes emit black images. Toggle it per-workflow with a
runtime attention node instead, so the nodes that misbehave under it can opt out.

Enabling it process-wide with `COMFY_EXTRA_ARGS=--use-sage-attention` in `.env` is
possible but applies to every node, including the ones it breaks. If you hit
black images with attention optimizations, ComfyUI's `--force-upcast-attention`
is the usual first thing to try.

## Troubleshooting

### Common Issues

1. **GPU Not Detected**
   - Ensure NVIDIA drivers are installed on host
   - Verify `nvidia-container-toolkit` is installed
   - Check `docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi`

2. **Out of Memory Errors**
   - Reduce batch size in ComfyUI
   - Set `COMFY_EXTRA_ARGS=--lowvram` in `.env` (24 GB cards and the large video models)
   - Use lower precision models

3. **Slow Performance**
   - Verify correct compute capability tag
   - Check GPU utilization with `nvidia-smi`
   - Ensure sufficient system RAM

### Build Issues

If custom node installation fails:
- Check the `node restore-snapshot` output in the build log — `cm-cli` reports
  per-node failures there
- Some nodes need dependencies beyond their `requirements.txt`, or conflict
  with ComfyUI core pins; see the explicit fix-up steps at the end of the
  `Dockerfile` for examples

## Architecture

- **Base**: `nvidia/cuda:13.0.0-devel-ubuntu24.04`; Python 3.13 in a `uv` venv at `/home/ubuntu/venv`
- **PyTorch**: `cu130` wheels from `download.pytorch.org`, re-pinned after the node installs
- **ComfyUI**: pinned by `ARG COMFYUI_VERSION` (currently 0.48.0), installed with `comfy-cli`
- **Build**: system deps → venv + torch → SageAttention 2.2 compiled for the target capability →
  SAM2 → ComfyUI → `comfy node restore-snapshot snapshot.json` → fix-ups (torch re-pin,
  `sqlalchemy>=2.0`, post-install steps, upstream node patches)

## Repository layout

| path | |
|---|---|
| `Dockerfile`, `snapshot.json`, `patches/` | the image |
| `compose.yaml`, `.env.example` | running it, one service per lane |
| `extra_model_paths.yaml` | maps the per-release model dirs onto ComfyUI's categories |
| `scripts/fetch_models.sh` | model downloads |
| `scripts/lane.sh`, `scripts/setup_dirs.sh` | `.env` loading for shell scripts, host directory setup |
| `scripts/bump_snapshot.py` | bump pinned custom nodes (`make bump-dry`, `make bump`) |
| `workflows/` | verified headless workflows, benches, the smoke test ([README](workflows/README.md)) |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

This Docker configuration is provided under the MIT License. Individual components may have their own licenses:

- ComfyUI: GPL-3.0 License
- Custom nodes: Various licenses (see individual node directories)
- NVIDIA containers: NVIDIA Deep Learning Container License

## Support

For issues related to:
- **ComfyUI**: Visit the [ComfyUI repository](https://github.com/comfyanonymous/ComfyUI)
- **Custom Nodes**: Check individual node repositories
- **Docker Image**: Open an issue in this repository

## References

- [NVIDIA PyTorch Container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch)
- [NVIDIA Deep Learning Framework Support Matrix](https://docs.nvidia.com/deeplearning/frameworks/support-matrix/index.html)  
- [CUDA GPU Compute Capabilities](https://developer.nvidia.com/cuda-gpus)
- [SM Architecture Matching Guide](https://arnon.dk/matching-sm-architectures-arch-and-gencode-for-various-nvidia-cards/)
