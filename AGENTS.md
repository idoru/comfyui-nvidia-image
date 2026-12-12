# AGENTS.md

Guide for coding agents (and people) working in this repo: setting it up on a new machine, running
and adding workflows, and the invariants not to break. Human-oriented docs: [README.md](README.md),
[workflows/README.md](workflows/README.md).

## What this repo is

- A Docker image for ComfyUI, built per NVIDIA compute capability (`make smXX`), with custom nodes
  pinned in `snapshot.json`.
- `compose.yaml`: one ComfyUI instance (**lane**) per GPU. Lane 0 = service `comfyui` on :8188; lane 1 =
  `comfyui-1` on :8189, enabled by `COMPOSE_PROFILES=dual`. Lanes share the models directory and
  nothing else.
- `workflows/`: headless, verified ComfyUI workflows (API JSON + builders + docs), benches that reproduce
  the numbers in the docs, and `smoke.py`, which runs every workflow once.

Mostly tested on RTX PRO 6000 Blackwell (`sm120`, 96 GB). Historically some of it ran on RTX 3090s
(`sm86`). One GPU is the default; two lanes are optional.

## Ground rules

- **All host-specific settings go in `.env`** (git-ignored; documented in `.env.example`). Never
  hardcode host paths, GPU indices or ports in scripts or docs; never commit `.env`. Code reads them
  through `scripts/lane.sh` (shell) or `workflows/lib/lanes.py` (Python).
- **Defaults are relative to the repo** (`./models`, `./output`, ...). Do not assume any particular
  disk layout, such as a separate models drive.
- **Do not change what an existing deployment runs by accident.** Before and after editing
  `compose.yaml`, compare the per-service hashes; identical hashes mean `docker compose up -d` will not
  recreate anything:

  ```bash
  docker compose config --hash '*'      # compare before/after your edit
  docker compose up -d --dry-run        # "Running" = untouched, "Recreate" = changed
  ```
- **Never start GPU work on a machine you were not asked to.** `make validate` runs no jobs;
  `make smoke` and the benches occupy a GPU for a long time. Check `curl -s localhost:8188/queue` first.
- Model weights never go in git. Workflow inputs follow the asset policy below.

## Setting up a new machine

Do the steps in order, and run the check after each before moving on.

1. **Host prerequisites.** NVIDIA driver, Docker with the Compose plugin, NVIDIA Container Toolkit.
   - Check: `nvidia-smi` lists the GPUs.
   - Check: `docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi` works.
   - Check: `docker compose version` is v2 or later.
   - Also needed on the host for the workflow scripts: `python3` (stdlib only), `curl`, and `ffmpeg`
     (for `verify.sh` and some benches). For model downloads: `hf` (the `huggingface_hub` CLI).

2. **Pick the image tag.** Use `nvidia-smi --query-gpu=name,compute_cap --format=csv`, then map 8.0 →
   `sm80`, 8.6 → `sm86`, 8.9 → `sm89`, 9.0 → `sm90`, 12.0 → `sm120`. Anything else is unsupported (see
   the README table).

3. **Build:** `make sm120` (or your tag). This takes a long time: it compiles SageAttention.
   - Check: `docker image ls comfy-skcfi`.

4. **Configure:** `cp .env.example .env`, then set only what differs from the defaults:
   - `COMFY_IMAGE` if the tag is not `sm120`.
   - `COMFY_MODELS_DIR` (and `COMFY_MODELS_MOUNT`) if the models should live on another disk. The full
     model set is several hundred GB, so check free space with `df -h`.
   - For two GPUs: `COMPOSE_PROFILES=dual`, plus `COMFY_GPU` / `COMFY_GPU_1` if lane 0 should not be GPU 0.
   - On 24 GB cards: `COMFY_EXTRA_ARGS=--lowvram`.
   - Check: `docker compose config` resolves the paths, GPUs and image you expect.

5. **Host directories:** `make dirs`. This creates every bind-mounted directory as the current user; if
   Docker created them instead, they would be root-owned and ComfyUI (uid 1000) could not write. It
   warns if a directory is not owned by uid 1000. Fix that with `sudo chown 1000:1000 <dir>`.

6. **Start:** `make up` (equivalent to `docker compose up -d`).
   - Check: `docker compose ps` shows `healthy` after about a minute.
   - Check: `curl -s localhost:8188/system_stats` returns JSON. Use `:8189` for lane 1.

7. **Models:** `make models ARGS=--dry-run` shows the plan and the space check, then run `make models`, or
   `make models ARGS="--only ltx25,h3,..."` for a subset; `scripts/fetch_models.sh -h` lists the groups.
   Gated repos need `hf auth login` or `HF_TOKEN`.

8. **Validate:** `make validate` (lane 1: `make validate LANE=1`). This fetches the third-party
   workflow inputs, uploads them, and checks all 32 smoke-test graphs against the live server. It
   queues nothing.
   - Check: `32/32 graphs valid`. A `FAIL` names the node and the missing value, and a missing model
     shows as a COMBO value that is not in the option list. Fetch that model (the workflow's doc has a
     Requirements table) and re-run.

9. **Smoke test (optional, uses the GPU for about an hour):** `make smoke`, or a subset with
   `python3 workflows/smoke.py --only 'ltx|birefnet'`.
   - Check: `N/N passed`. Results are in `<output>/newmodels/smoke/results.json` and outputs under
     `smoke/` in the lane's output directory.

## Running workflows

```bash
python3 workflows/smoke.py --list                  # one job per workflow, with dependencies
python3 workflows/run.py --list                    # experiment suites (resumable, results under <output>/newmodels/m048/)
python3 workflows/run.py ideogram --lane 1         # run a suite on lane 1
workflows/ltx-2.5/run.sh "prompt" 12345            # per-family helpers; LANE=1 for the second lane
python3 workflows/lib/validate.py some_graph.json  # static check of any API JSON
python3 workflows/lib/comfy_client.py wf.json      # submit any API JSON, wait, print timings and outputs
```

- Every `*.json` in a family directory is a standalone API-format graph; `workflows/README.md` explains
  how to submit one with plain `curl`.
- Builders (`build_workflow.py`) regenerate graphs with other parameters; each family's `.md` file is the
  doc.
- Benches (`bench.py` etc.) reproduce the numbers in the docs and write to `<output>/newmodels/<name>/`.

### Dependencies between workflows, and the asset policy

Some workflows consume another workflow's output; RelayVSR, for example, upscales a HyperFlow clip,
and BiRefNet cuts out an Ideogram still. `workflows/lib/jobs.py` models this: a `Job` declares `deps`
(job keys), and a dependency resolves to:

1. a **checked-in copy**, if the job lists one in `assets={key: path}`. This is the default, so a job
   can be reproduced on its own with a fixed input;
2. otherwise, the producer's recorded output in the results files.

`--regen` (`smoke.py`, `run.py`) skips the checked-in copies, so producers must run first; this tests
the chain end to end. `smoke.py --regen --update-assets` then refreshes the checked-in copies from the
fresh outputs, which is a deliberate change because generation is not bit-exact.

Where inputs live:

| kind | where | in git? |
|---|---|---|
| inputs we made, or a producer workflow's output used as a fixed input | `workflows/<family>/assets/` | yes, plain git (each file is a few MB at most; no LFS) |
| third-party files published at a stable URL (Comfy-Org templates, model-card samples) | listed in `workflows/<family>/assets/fetch.txt` (sha256 + URL pinned to a commit), downloaded to `assets/fetched/` by `workflows/lib/fetch_assets.py` | no, fetched on demand |
| assets derived from public sources by a script (`prep_assets.sh` + `sources.conf` + `SOURCES.md`) | `workflows/{ltx-2.5,minimax-h3}/assets/` | outputs yes, downloaded sources no |
| model weights | `COMFY_MODELS_DIR`, via `scripts/fetch_models.sh` | never |

Keep any single checked-in asset under about 2 MB. Prefer a `fetch.txt` entry whenever the upstream file
is published.

## Adding a workflow family

`workflows/<family>/` (directory named after the model):

- `build_workflow.py`: functions that return an API graph, plus a CLI. Use `lib/graph.py` (`G`, `L`,
  `finalize`) for hand-written graphs, or `lib/flatten.py` for UI templates (keep the template in `tpl/`).
- `<family>.md`: what it does, its Requirements (model files and their category directories), the
  recipe, measured numbers with the hardware they were measured on, and gotchas.
- Optional: frozen `*.json` snapshots of the default graph, `suites.py` (`SUITES = {name: fn -> [Job]}`,
  `INPUTS = assets dir`), `bench.py`, and `assets/` with `fetch.txt` / `SOURCES.md`.
- Add one job to `jobs()` in `workflows/smoke.py`. If it consumes another workflow's output, give it
  `deps` and a checked-in copy in `assets`.
- Add its models to `scripts/fetch_models.sh`, and add a mapping to `extra_model_paths.yaml` if it
  uses a per-release directory.
- Check: `make validate` passes; `python3 workflows/smoke.py --only <family>` passes.

Scripts import shared code with `sys.path.insert(0, <workflows>/lib)`. Directory names contain `-` and
`.`, so load another family's module with `jobs.load("<family>", "<module>")`, not `import`.

## Gotchas

- **Lane 0's `input/` is inside the container** and is wiped on recreate. The scripts upload what they
  use on every run. Lane 1's `input/` is a bind mount.
- **Host RAM, not VRAM, is usually the limit** with the big video models. Run one generation per lane at
  a time, and `POST /free` between model families.
- **`regen-2k`'s refine step reads a latent cache the draft wrote inside the container**, so the draft
  and refine must run on the same lane.
- **ComfyUI 0.48.0 retired the Spark-H3 attention node.** Bench configs using `attn="spark"` or
  `"speed"` in `pi-h3/` and `regen-2k/` reproduce older numbers and fail on 0.48; the builders default to
  `--attn native`.
- **`ming-image/layer_metrics.py` needs Pillow and numpy**, which the host may lack, so run it with the
  image's Python (command in `ming-image/ming_image.md`).
- **`workflows/compare-site/gen_site.py`** builds the maintainer's comparison site from the bench
  results. It needs the hyperflow and ph3 results to exist; every other page is optional.
- **Peak VRAM is sampled on the lane's host GPU** (`GPU_INDEX`, from `COMFY_GPU`). It includes other
  processes on that card.
