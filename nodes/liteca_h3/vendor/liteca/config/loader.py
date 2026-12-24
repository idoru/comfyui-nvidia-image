# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Read model YAML as validated LiteCa settings."""

from importlib.resources import files

from liteca.config.schema import LiteCaConfig

_LEGACY_PRESETS = {
    "flux1_dev": "flux",
    "qwen_image_2512": "qwen_image",
    "wan21_t2v": "wan",
    "hunyuan_video_1_0_t2v": "hunyuan_video",
}


def load_model_config(model: str) -> LiteCaConfig:
    """Load the packaged config.yaml for a model directory."""
    if not model.isidentifier():
        raise ValueError("model config name must be a directory identifier")
    resource = files("liteca").joinpath("models", model, "config.yaml")
    if not resource.is_file():
        raise ValueError(f"unknown LiteCa model config: {model!r}")
    try:
        from yaml import safe_load
    except ImportError as error:
        raise ImportError(
            "install liteca[presets] to load YAML model configs"
        ) from error

    values = safe_load(resource.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"LiteCa model config {model!r} must be a mapping")
    if isinstance(values.get("coefficient_bounds"), list):
        values["coefficient_bounds"] = tuple(values["coefficient_bounds"])
    return LiteCaConfig(**values)


def load_preset(name: str) -> LiteCaConfig:
    """Load a model config using a model name or a previous preset name."""
    return load_model_config(_LEGACY_PRESETS.get(name, name))
