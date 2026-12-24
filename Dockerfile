FROM nvidia/cuda:13.0.0-devel-ubuntu24.04 AS base
#Set compute capability accordingly.
#  8.0 e.g. A100.
#  8.6 e.g. 3090.
#  8.9 e.g. 4090.
#  9.0 e.g. H100, GH200
#  12.0 e.g. 5090, RTX PRO 6000 Blackwell (B200 is 10.0, not built here)
#See https://arnon.dk/matching-sm-architectures-arch-and-gencode-for-various-nvidia-cards/ for more.
ARG COMPUTE_CAPABILITY="9.0"
ENV COMPUTE_CAPABILITY=${COMPUTE_CAPABILITY}
# USER root is default for nvidia/cuda images, but explicit declaration causes
# "unable to find user root" in some Docker-in-Docker setups. Omit it.
# apt GPG keys for Ubuntu/CUDA repos expire; skip signature checks for local builds
# Skip apt upgrade in container — unnecessary and OOMs on disk (1.9GB)
RUN apt update -o Acquire::AllowInsecureRepositories=true -o Acquire::AllowReleaseInfoChange=true && \
  apt install -y git curl libgl1 libopengl0 libglx0 ninja-build fonts-roboto libcairo2-dev pkg-config python3-dev build-essential && apt-get clean && \
  rm -rf /var/lib/apt/lists/*

USER ubuntu
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/home/ubuntu/venv/bin:/home/ubuntu/.local/bin:${PATH}"

#Setup comfy via comfy-cli; build SageAttention 2.2 from source against the venv torch
FROM base AS comfy-skcfi

ENV USE_NINJA=1 \
    TORCH_CUDA_ARCH_LIST=${COMPUTE_CAPABILITY} \
    EXT_PARALLEL=4 \
    NVCC_APPEND_FLAGS="--threads 8" \
    MAX_JOBS=0 \
    DEBUG=0

#uv's 30s default read timeout plus parallel multi-hundred-MB wheel downloads
#(cuDNN, cupti from pypi.nvidia.com) intermittently fails the build with
#"operation timed out". ARGs are visible to RUN but not baked into the image.
ARG UV_HTTP_TIMEOUT=300
ARG UV_CONCURRENT_DOWNLOADS=4

#Exact cu130 torch pins. Unpinned, `comfy install --fast-deps` (and later node
#requirements) resolve torch from PyPI, which since 2.15 defaults to cu132: torch
#moves to cu132, torchaudio (last cu130 release 2.11) stays on cu130 and refuses
#to import, and SageAttention is left built against a different torch. A bare
#"torch" in the re-pin below is satisfied by whatever is installed, so it can't
#undo that; exact local versions can.
ARG TORCH_VERSION=2.14.1+cu130
ARG TORCHVISION_VERSION=0.29.1+cu130
ARG TORCHAUDIO_VERSION=2.11.0+cu130

#Create the venv, install comfy-cli + the cu130 torch wheels we want comfy to use
RUN uv venv -p 3.13 /home/ubuntu/venv && . /home/ubuntu/venv/bin/activate && \
  uv pip install -U pip packaging nvidia-ml-py PyOpenGL PyOpenGL_accelerate soundfile comfy-cli && \
  uv pip uninstall torch torchvision torchaudio torchtext torchdata && \
  uv pip install --index-url "https://download.pytorch.org/whl/cu130" \
    "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}"

#SageAttention 2.2 — needs a per-CC patched setup.py, not pip-resolvable.
#Pinned to a commit for reproducibility. setup.py hardcodes -std=c++17 but the
#cu130 torch wheels (>=2.13) require C++20 in their headers, so bump it.
ARG SAGEATTENTION_COMMIT=d1a57a5
RUN cd /home/ubuntu && git clone https://github.com/thu-ml/SageAttention.git && \
  cd /home/ubuntu/SageAttention && git checkout ${SAGEATTENTION_COMMIT} && \
  sed -i 's/^compute_capabilities = set()/compute_capabilities = {"'${COMPUTE_CAPABILITY}'"}/' setup.py && \
  sed -i 's/-std=c++17/-std=c++20/g' setup.py && \
  . /home/ubuntu/venv/bin/activate && uv pip install -e . --no-build-isolation

#sam2 — special build, not a ComfyUI custom node
RUN cd /home/ubuntu && . /home/ubuntu/venv/bin/activate && \
  git clone https://github.com/facebookresearch/sam2 && cd sam2 && uv pip install -e . --no-build-isolation

#ComfyUI install via comfy-cli (replaces manual git clone of ComfyUI + ComfyUI-Manager).
#--skip-torch-or-directml leaves the cu130 wheels we just installed alone.
#--fast-deps uses uv for ComfyUI core requirements; it writes override.txt into
#cwd, so cd somewhere writable first.
#--version pins core. comfy-cli defaults to "nightly" (latest master commit),
#which makes the image non-reproducible: the same Dockerfile silently produced
#0.30.0 on an earlier build. Pin it like snapshot.json pins the custom nodes.
#0.32.0 is the minimum for LTX-2.5 — it parameterises the LTXAV text-encoder
#body (0.30.0 hardcodes Gemma3, so the Gemma4 encoder fails to unpack) and adds
#the na_diffusion_decoder the 2.5 video VAE needs. It also carries MiniMax-H3 fixes.
#0.35.1 pulls comfy-kitchen 0.2.33: Sol-Attn sparse attention (BlockSparseAttention
#node, sm120-capable) plus the ck-attention fp32 guard.
#0.40.0 supersedes the in-place 0.37.0 upgrade the qwen21 image carried (Qwen 2.1).
#0.43.2 adds FLUX 3 Image Klein (flux3 text encoder, Flux3LayoutPrompt,
#ReferenceMultiLatent); 0.42.x was the first with it.
#0.44.0 adds P-H3-Image (PH3ImageConditioning, its minimax text encoder and
#VAE variants).
#0.45.0 adds MiniMax-H3-Image (MiniMaxH3ImageConditioning, TextGenerateV2,
#template pack 0.11.105) and is the first release carrying RelayVSR (#17511),
#so the 63e5bf59 master pin is no longer needed. Set COMFYUI_COMMIT to pin a
#master commit on top of COMFYUI_VERSION when a feature is master-only.
#0.47.0 carries PAN2 (#17755, in 0.46.0), so the LongCat patch below shrinks to
#PR #17831 alone, and comfy-kitchen 0.2.42 (#17913), which Kandinsky ImageSR's
#INT8 ConvRot weights need.
#0.48.0 adds Ideogram 4.6 (Ideogram46MagicPrompt, Ideogram46Snapback),
#BiRefNet-v2, Direct3D-V3 and the spark-attn method of BlockSparseAttention
#(which replaces the ComfyUI-Spark-H3 attention node, see below).
#PAN2, Ming-Image, Pixal3D and Wan-Animate-2 were already native.
#0.49.2 adds the seamless-tiling nodes Comfy Tatami's templates need (SeamlessTiling,
#SeamlessTilingVAE, ImageOffset and ModelSamplingAuraFlow's img_to_img_velocity mode,
##18431) and carries the P-H3-Image tap fix (#18368), so that patch is dropped.
ARG COMFYUI_VERSION=0.49.2
ARG COMFYUI_COMMIT=
RUN cd /home/ubuntu && . /home/ubuntu/venv/bin/activate && \
  if [ -n "${COMFYUI_COMMIT}" ]; then pin="--version nightly --commit ${COMFYUI_COMMIT}"; \
  else pin="--version ${COMFYUI_VERSION}"; fi && \
  comfy --skip-prompt --no-enable-telemetry --workspace=/home/ubuntu/ComfyUI install \
    --nvidia --skip-torch-or-directml --fast-deps $pin && \
  if [ -n "${COMFYUI_COMMIT}" ]; then \
    test "$(git -C /home/ubuntu/ComfyUI rev-parse HEAD)" = "${COMFYUI_COMMIT}"; fi

#Restore custom nodes from snapshot. cm-cli clones each node and runs
#`pip install -r requirements.txt` + `python install.py` per-node. We don't
#use --uv-compile: it does a post-pass `uv pip compile` across all 49 nodes
#which (a) rejects valid `git+https://...` deps used by Impact-Pack /
#was-node-suite and (b) trips on ComfyUI-Copilot's `sqlalchemy<2.0` pin.
COPY --chown=ubuntu:ubuntu snapshot.json /home/ubuntu/snapshot.json
RUN cd /home/ubuntu && . /home/ubuntu/venv/bin/activate && \
  comfy --skip-prompt --no-enable-telemetry --workspace=/home/ubuntu/ComfyUI \
    node restore-snapshot /home/ubuntu/snapshot.json

# Ideogram 4 custom nodes — ComfyUI-Ideogram4 (official: Magic Prompt, Pipeline
# Loader, Generate) + ComfyUI-Ideogram4-Toolkit (visual prompt builder, color
# picker, style presets, etc.). Both are in snapshot.json and restored above.
# After restore, re-pin torch to cu130: the `ideogram-4` core package requires
# `torch>=2.11` and pip may have swapped our wheel. Also ensure bitsandbytes is
# present (ships cu130 wheels since 0.49).
RUN . /home/ubuntu/venv/bin/activate && \
  uv pip install --index-url "https://download.pytorch.org/whl/cu130" \
    "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}" && \
  uv pip install bitsandbytes

# ComfyUI-Manager is NOT installed here. Since Manager v4 it ships as the pip
# package `comfyui_manager`, pinned by ComfyUI core's manager_requirements.txt
# and installed by `comfy install` above; that package is what the
# --enable-manager-legacy-ui flag in CMD drives. cm-cli also excludes itself
# from `node restore-snapshot`, so a snapshot.json entry for it is inert.
# Cloning it into custom_nodes as well gets you a second, unpinned copy.

# ComfyUI-Workflow-Models-Downloader — server-side model downloads from workflow
# metadata (properties.models). ComfyUI core's "Missing Models" UI only opens
# browser download links (saves to client, not server). ComfyUI-Manager's model
# download is whitelist-only (model-list.json). This node fills the gap: it
# scans loaded workflows for missing models and downloads them into the correct
# server-side folders from HuggingFace/CivitAI/direct URLs.
RUN cd /home/ubuntu/ComfyUI/custom_nodes && \
  git clone https://github.com/slahiri/ComfyUI-Workflow-Models-Downloader.git && \
  cd ComfyUI-Workflow-Models-Downloader && \
  . /home/ubuntu/venv/bin/activate && \
  pip install -r requirements.txt

# Force sqlalchemy back to 2.x — ComfyUI core needs it and ComfyUI-Copilot's
# requirements.txt downgrades it to <2.0 during the per-node install above.
RUN . /home/ubuntu/venv/bin/activate && uv pip install -U 'sqlalchemy>=2.0'

# Spark-H3 — kept for its MiniMax-H3 AV latent cache nodes (Save/LoadMiniMaxH3AVLatentCache),
# which the Open-H3-Regenerate draft -> refine split uses. Its Spark-Attn node
# (MiniMaxH3SparkAttentionSM120) no longer runs on ComfyUI 0.48.0 (it builds core's
# SparseAttnPatch without the constructor's new spark_attn argument; 0.2.0 is still the
# latest release): use core's BlockSparseAttention "spark-attn" method (#17988) instead,
# as the pi-h3 and regen-2k builders now do. Released only as a per-arch zip
# (SM86/89/120) carrying a prebuilt `spark-h3-kitchen` wheel that installs
# beside comfy-kitchen without touching it. Its install.py needs a visible GPU
# to pick the arch, so install the bundled wheel directly, which is all it does.
# The 0.2.0 SM86/89 zips hide their own node, so rewrite the hidden-node list
# (upstream's documented workaround) for every arch.
ARG SPARK_H3_VERSION=0.2.0
RUN case "${COMPUTE_CAPABILITY}" in \
    8.6) sm=sm86; SM=SM86;; 8.9) sm=sm89; SM=SM89;; 12.0) sm=sm120; SM=SM120;; \
    *) echo "Spark-H3: no build for CC ${COMPUTE_CAPABILITY}, skipping"; exit 0;; esac && \
  cd /home/ubuntu/ComfyUI/custom_nodes && . /home/ubuntu/venv/bin/activate && \
  zip=ComfyUI-Spark-H3-${SPARK_H3_VERSION}-linux-x86_64-${sm}-cu130.zip && \
  url=https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v${SPARK_H3_VERSION} && \
  curl -fsSLO "$url/$zip" && curl -fsSL "$url/SHA256SUMS.txt" | grep -F "  $zip" | sha256sum -c - && \
  python -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall('.')" "$zip" && rm "$zip" && \
  uv pip install --no-deps ComfyUI-Spark-H3/wheelhouse/spark_h3_kitchen-0.2.37+*.whl && \
  sed -i "s/^_HIDDEN_ARCHITECTURE_NODES = .*/_HIDDEN_ARCHITECTURE_NODES = tuple(n for n in ('MiniMaxH3SparkAttentionSM86', 'MiniMaxH3SparkAttentionSM89', 'MiniMaxH3SparkAttentionSM120') if n != 'MiniMaxH3SparkAttention${SM}')/" \
    ComfyUI-Spark-H3/__init__.py

# Core patches for features still in open upstream PRs, applied on top of the
# pinned release. Each patch is cut against COMFYUI_VERSION: a version bump the
# patch no longer applies to fails the build here instead of shipping a broken
# node. Drop a patch once its PR is in the pinned release.
#   comfyui-longcat-avatar-pr17831.patch — LongCat-Video-Avatar 1.6 native
#   nodes (LongCatAvatarToVideo, LongCatCache, GetAudioDuration):
#   Comfy-Org/ComfyUI#17831 at e245f09 (still open as of 0.49.2, which it
#   applies to unchanged). The PAN2 helpers it imports are upstream since 0.46.0.
ARG COMFYUI_PATCHES="comfyui-longcat-avatar-pr17831.patch"
COPY --chown=ubuntu:ubuntu patches/ /home/ubuntu/patches/
RUN cd /home/ubuntu/ComfyUI && for p in ${COMFYUI_PATCHES}; do \
    echo "applying $p" && git apply --whitespace=nowarn "/home/ubuntu/patches/$p" || exit 1; done

# ComfyUI-OpenH3Regenerate2KIC — helper nodes for Open-H3-Regenerate-2K-IC
# (draft prep, the official prompt prefix and sigma grids, and the target latent
# with the bundled official silence latent pinned on the audio rows). Pure
# Python on core nodes, no requirements. Kept out of snapshot.json so adding it
# doesn't re-run the whole node restore.
ARG OPENH3_IC_COMMIT=a85bd9664a752637c5ec88bf4b1930b4688fc251
RUN cd /home/ubuntu/ComfyUI/custom_nodes && \
  git clone https://github.com/slmonker/ComfyUI-OpenH3Regenerate2KIC.git && \
  git -C ComfyUI-OpenH3Regenerate2KIC checkout -q ${OPENH3_IC_COMMIT}

# Kandinsky 6.0 VSR 2.0 (kandinsky6-sr) and Kandinsky ImageSR 2.0
# (kandinsky-imagesr), from the Comfy Registry at pinned versions. Installed from
# the registry zips rather than `comfy node registry-install`, which would pip
# install their requirements: kandinsky-imagesr pins huggingface-hub<2 and would
# downgrade the 2.x that transformers/diffusers here use. Everything else they
# list is already present except loguru. Weights: scripts/fetch_models.sh
# --only k6vsr,imagesr (paths in extra_model_paths.yaml).
ARG KANDINSKY6_SR_VERSION=0.1.4
ARG KANDINSKY_IMAGESR_VERSION=0.1.2
RUN cd /home/ubuntu/ComfyUI/custom_nodes && . /home/ubuntu/venv/bin/activate && \
  for n in kandinsky6-sr:${KANDINSKY6_SR_VERSION} kandinsky-imagesr:${KANDINSKY_IMAGESR_VERSION}; do \
    id=${n%%:*}; v=${n##*:}; \
    curl -fsSL -o /tmp/$id.zip "https://cdn.comfy.org/kandinskylab/$id/$v/node.zip" && \
    python -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" /tmp/$id.zip $id && \
    rm /tmp/$id.zip || exit 1; done && \
  uv pip install "loguru>=0.7"

# ComfyUI-Frame-Interpolation has a post-install model fetch not covered by requirements.txt
RUN . /home/ubuntu/venv/bin/activate && \
  cd /home/ubuntu/ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation && python install.py

# Nodes kept in this repo (nodes/): LiteCa-H3, LiteCa feature caching for the native MiniMax-H3.
# Pure PyTorch, no extra requirements; see nodes/liteca_h3/VENDORED.md.
COPY --chown=ubuntu:ubuntu nodes/liteca_h3 /home/ubuntu/ComfyUI/custom_nodes/liteca_h3

ENV PORT=8188
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Per-machine ComfyUI flags, set from docker-compose. Memory flags (--lowvram,
# --normalvram, --highvram) belong here, not baked into the image: the right
# choice depends on the card and on how many instances share it.
# SageAttention 2.2 is compiled into the image but deliberately NOT enabled
# globally — it makes some nodes emit black images. Toggle it per-workflow with
# a runtime attention node instead of via --use-sage-attention here.
ENV COMFY_EXTRA_ARGS=""
USER ubuntu
WORKDIR /home/ubuntu/ComfyUI
# Shell form (not JSON) so ${PORT}/${COMFY_EXTRA_ARGS} expand; `exec` replaces
# the shell so SIGTERM reaches ComfyUI and `docker compose down` stops cleanly.
CMD exec python main.py --enable-manager-legacy-ui --listen 0.0.0.0 --port ${PORT} ${COMFY_EXTRA_ARGS}
