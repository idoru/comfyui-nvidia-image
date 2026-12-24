# Contributing

Issues and pull requests are welcome: bug reports, results from GPUs other than the RTX PRO 6000,
requests for custom nodes, and new workflows.

## Reporting a problem

Include the GPU and image tag (`comfy-skcfi:smXX`), the host driver version (`nvidia-smi`), your `.env`
(without secrets), and the command you ran with its full output. For a workflow failure,
`python3 workflows/smoke.py --validate --only <family>` output is usually the fastest way to see what
is missing.

## Changing the image

- **Custom nodes** are pinned by commit in `snapshot.json`. To add one, add its repo URL and commit
  under `git_custom_nodes`. If it needs more than `requirements.txt` / `install.py` (a post-install
  model fetch, or a patch for an upstream bug), add an explicit, commented step near the end of the
  `Dockerfile` next to the existing ones.
- **ComfyUI-Manager** is not in `snapshot.json`: since v4 it is the pip package `comfyui_manager`,
  pinned by ComfyUI's `manager_requirements.txt` and installed by `comfy install` (`cm-cli` also
  skips itself in `restore-snapshot`).
- **Bumping pins**: `make bump-dry` shows what moved; `make bump` rewrites `snapshot.json`.
- **Core ComfyUI** is pinned by `ARG COMFYUI_VERSION` in the `Dockerfile`. `patches/` holds unreleased
  upstream PRs that the image applies.

CI (`.github/workflows/checks.yml`) only runs quick checks: hadolint and shellcheck errors, Python
syntax and undefined names, JSON, the compose file, and `smoke.py --list`. It does not build the
image, which is too big for hosted runners, so the steps below are on you.

Before sending a change: build it (`make smXX`), start it (`make up`), and run `make validate`. If you
can spare the GPU time, also run `make smoke`, or the subset your change touches
(`python3 workflows/smoke.py --only REGEX`). Say in the PR which GPU you tested on.

## Adding a workflow

See "Adding a workflow family" in [AGENTS.md](AGENTS.md). In short: one directory per model family
with a builder, a doc that states what was verified and how, a job in `workflows/smoke.py`, and its
models in `scripts/fetch_models.sh`. Do not add a workflow on the strength of "the graph submits
without errors"; check that it produced the result it claims (see `workflows/README.md`).

## Conventions

- Host-specific settings go in `.env`, never in code or docs (see AGENTS.md, "Ground rules").
- Commit messages: `type: summary` (`feat`, `fix`, `docs`, `chore`, `refactor`).
- No model weights in git. Inputs follow the asset policy in AGENTS.md.
