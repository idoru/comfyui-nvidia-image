"""LiteCa-H3: LiteCa feature caching (arXiv 2612.06318) for ComfyUI's native MiniMax-H3."""

import os
import sys

# LiteCa's math is vendored unmodified (see VENDORED.md); it imports itself as `liteca`.
_VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

from .h3 import patch  # noqa: E402


class LiteCaH3:
    CATEGORY = "model_patches"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    DESCRIPTION = ("Feature caching for MiniMax-H3 text-to-video: full compute on the first warmup_steps steps and "
                   "every refresh_interval steps after, LiteCa forecasts on the others. Defaults are the paper's "
                   "MiniMax-H3 setting. CFG 1, t2v only.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "gate_rank": ("INT", {"default": 3, "min": 0, "max": 8,
                                  "tooltip": "aggregated feature caches per anchor; 0 = residual caching"}),
            "warmup_steps": ("INT", {"default": 8, "min": 1, "max": 200}),
            "refresh_interval": ("INT", {"default": 5, "min": 1, "max": 50}),
            "forecast": (["taylor", "hermite", "reuse"], {"default": "taylor"}),
            "max_order": ("INT", {"default": 1, "min": 0, "max": 3}),
            "correction": (["ttc", "fixed"], {"default": "ttc"}),
        }}

    def apply(self, model, gate_rank, warmup_steps, refresh_interval, forecast, max_order, correction):
        return (patch(model, gate_rank=gate_rank, warmup_steps=warmup_steps, refresh_interval=refresh_interval,
                      forecast=forecast, max_order=max_order, correction=correction),)


NODE_CLASS_MAPPINGS = {"LiteCaH3": LiteCaH3}
NODE_DISPLAY_NAME_MAPPINGS = {"LiteCaH3": "LiteCa feature cache (MiniMax-H3)"}
