# ComfyUI NVIDIA Docker Image

A Docker image for [ComfyUI](https://github.com/comfyanonymous/ComfyUI) built per NVIDIA compute
capability, with ~54 pinned custom nodes, SageAttention 2.2 and the model families of recent ComfyUI
releases, plus a library of **verified headless workflows** ([`workflows/`](workflows/README.md)) and a
smoke test that runs every one of them to check a setup.

I got tired of setting up ComfyUI again and again on different machines, and wanted a simple way to
run several instances on a multi-GPU machine, so I wrote this.

Developed and measured on two RTX PRO 6000 Blackwell cards (`sm120`, 96 GB), one ComfyUI instance per
card; timings and VRAM figures in the docs come from there. One GPU is the default. Other build
targets compile but are untested.

## Quick start

Prerequisites: an NVIDIA driver, Docker with the Compose plugin, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) (check:
`docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi`).

```bash
git clone https://github.com/idoru/comfyui-nvidia-image.git
cd comfyui-nvidia-image

make sm120                 # build the image (make help lists the other targets)
cp .env.example .env       # optional: every setting has a default
make up                    # creates the host directories, then docker compose up -d
```

ComfyUI is then at http://localhost:8188. With no `.env`, everything lives in this directory
(`./models`, `./output`, `./user`, `./triton-cache`) and one instance runs on GPU 0 using
`comfy-skcfi:sm120`. Set `COMFY_IMAGE` in `.env` for another build.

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

## Building

```bash
make sm120     # RTX PRO 6000 / RTX 50 series (compute capability 12.0)
make help      # other targets (sm80, sm86, sm89, sm90) and commands
```

Equivalent to `docker build --build-arg COMPUTE_CAPABILITY=12.0 -t comfy-skcfi:sm120 .`. `patches/` holds core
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
time via `comfy node restore-snapshot`; that file is the complete list (~54 nodes).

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

## Architecture

- **Base**: `nvidia/cuda:13.0.0-devel-ubuntu24.04`; Python 3.13 in a `uv` venv at `/home/ubuntu/venv`
- **PyTorch**: `cu130` wheels from `download.pytorch.org`, re-pinned after the node installs
- **ComfyUI**: pinned by `ARG COMFYUI_VERSION` (currently 0.49.2), installed with `comfy-cli`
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

MIT for this repository. ComfyUI is GPL-3.0; custom nodes and NVIDIA base images carry their own licenses.
