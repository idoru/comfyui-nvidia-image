#!/usr/bin/env python3
"""BiRefNet v2 background removal (native, ComfyUI 0.48.0): RGBA cutout + mask.

    python3 build_workflow.py still.png [--model v2_dis5k] [--resolution 1024] > wf.json

Mirrors utility_birefnet_v2_remove_background. Models: v1 and v2 DIS5K / lite /
HRSOD / COD. Experiments: suites.py; doc: birefnet_v2.md.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from graph import G, L, finalize  # noqa: E402


BIREFNET = {
    "v1": "birefnet.safetensors",
    "v2_dis5k": "birefnet_v2_dis5k_bf16.safetensors",
    "v2_lite": "birefnet_v2_lite_dis5k_bf16.safetensors",
    "v2_hrsod": "birefnet_v2_hrsod_bf16.safetensors",
    "v2_cod": "birefnet_v2_cod_bf16.safetensors",
}


def birefnet(image, model="v2_dis5k", resolution=1024, prefix="m048/birefnet/out"):
    """Remove Background as in utility_birefnet_v2_remove_background: RGBA cutout + the mask."""
    g = G()
    img = g.add("LoadImage", image=image)
    bgm = g.add("LoadBackgroundRemovalModel", bg_removal_name=BIREFNET[model])
    mask = g.add("RemoveBackground", bg_removal_model=L(bgm), image=L(img), resolution=resolution)
    rgba = g.add("JoinImageWithAlpha", image=L(img), alpha=L(g.add("InvertMask", mask=L(mask))))
    g.add("SaveImage", images=L(rgba), filename_prefix=prefix)
    g.add("SaveImage", images=L(g.add("MaskToImage", mask=L(mask))), filename_prefix=prefix + "_mask")
    return finalize(g)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("image", help="input image name (already uploaded)")
    p.add_argument("--model", choices=sorted(BIREFNET), default="v2_dis5k")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--prefix", default="birefnet/out")
    a = p.parse_args()
    print(json.dumps(birefnet(a.image, a.model, a.resolution, prefix=a.prefix), indent=1))


if __name__ == "__main__":
    main()
