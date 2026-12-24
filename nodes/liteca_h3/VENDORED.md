# Vendored: LiteCa

- Upstream: https://github.com/samynhn/LiteCa (Apache-2.0, `vendor/LICENSE`, `vendor/NOTICE`)
- Paper: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration, arXiv 2612.06318
- Commit: `b123ec141e023b89f1a28c8f408c64fd35113e9e` (2026-12-18)

## What is here

`vendor/liteca/` holds these files from upstream `src/liteca/`, **byte-for-byte unmodified**:

- `errors.py`
- `config/__init__.py`, `config/loader.py`, `config/schema.py`
- `core/__init__.py`, `accumulation.py`, `calibration.py`, `forecast.py`, `history.py`, `ports.py`,
  `precision.py`, `rank_policy.py`, `runtime.py`, `solver.py`, `types.py`
- `forecasters/*.py`

`vendor/liteca/__init__.py` is ours: upstream's imports the Diffusers and ComfyUI backends, which are
not vendored.

Not vendored: `backends/`, `bindings/`, `framework/`, `models/`, `schedules/`, `api.py`, `handle.py`,
the CLI runners and `integrations/`. Upstream binds MiniMax-H3 only through Diffusers, and its ComfyUI
node is FLUX.1-only, so `h3.py` is a new binding to ComfyUI's native H3 that drives the vendored
runtime.

Check the copy against upstream:

```bash
git clone https://github.com/samynhn/LiteCa /tmp/liteca && git -C /tmp/liteca checkout b123ec1
cd nodes/liteca_h3/vendor/liteca && find . -name '*.py' ! -path ./__init__.py \
  | xargs -I{} cmp {} /tmp/liteca/src/liteca/{}
```

## Review (2026-12-23)

The whole upstream repository was read before vendoring. The vendored code is plain PyTorch:
no eval/exec, pickle or unsafe `torch.load`, subprocess, native code, network access, file writes,
environment reads or install hooks. YAML presets are read with `safe_load`, and only if
`load_model_config` is called, which this node does not do. Things kept in mind:

- `gate_rank` sizes per-anchor GPU buffers; the node caps it at 8.
- Upstream's ComfyUI node package is also named `liteca` and depends on `liteca` from PyPI; we do
  not install either.
- Upstream's `integrations/diffusers/*.patch` edits the installed diffusers; not used.
