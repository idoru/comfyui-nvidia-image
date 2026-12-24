#!/usr/bin/env python3
"""Wan-Animate-2 14B (native, ComfyUI 0.48.0): reference character + driving video -> motion transfer.

    python3 build_workflow.py ref.png drive.mp4 "Character Description: ..." "A girl dancing ..." \
        [--variant lora|distill] > wf.json

The video_wan_animate2 template (tpl/), flattened by ../lib/flatten.py with its
segment loop kept live, inputs and model swapped. Experiments: suites.py; doc:
wan_animate_2.md.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
import flatten as flat  # noqa: E402


def _one(g, cls, **match):
    ids = [k for k, v in g.items() if v["class_type"] == cls and all(v["inputs"].get(a) == b for a, b in match.items())]
    if len(ids) != 1:
        raise ValueError("expected one %s %s, found %s" % (cls, match, ids))
    return ids[0]


def wan_animate2(ref_image, drive_video, character, motion, variant="lora", seed=42, prefix="m048/wan_animate2/out"):
    """video_wan_animate2 (flattened, its segment loop kept live so the whole driving video is
    animated), with only the inputs and the model swapped:

      lora:    wan_animate_2 + lightx2v I2V step-distill LoRA, 6 steps lcm, cfg 1 (the template)
      distill: wan_animate_2_distill, no LoRA, 10 steps lcm, cfg 1 (video_wan_animate2_distilled's
               sampler; that template itself only renders the first 81-frame segment)
    """
    g, _, _ = flat.flatten(json.load(open(os.path.join(HERE, "tpl", "video_wan_animate2.json"))))
    g[_one(g, "LoadImage")]["inputs"]["image"] = ref_image
    g[_one(g, "LoadVideo")]["inputs"]["file"] = drive_video
    wa = g[_one(g, "WanAnimate2ToVideo")]["inputs"]
    g[wa["positive"][0]]["inputs"]["text"] = character
    g[wa["positive_pose"][0]]["inputs"]["text"] = motion
    g[_one(g, "SamplerCustom")]["inputs"]["noise_seed"] = seed
    if variant == "distill":
        lora = _one(g, "LoraLoaderModelOnly")
        unet = g[lora]["inputs"]["model"]
        for v in g.values():  # bypass the LoRA
            for k, x in v["inputs"].items():
                if x == [lora, 0]:
                    v["inputs"][k] = unet
        del g[lora]
        g[unet[0]]["inputs"]["unet_name"] = "wan_animate_2_distill_int8_convrot.safetensors"
        g[_one(g, "BasicScheduler")]["inputs"]["steps"] = 10
    saves = sorted((k for k, v in g.items() if v["class_type"] == "SaveVideo"), key=int)
    for k in saves:  # the one fed by the stitched side-by-side is the comparison
        stitched = "ImageStitch" in json.dumps([g[x]["class_type"] for x in _upstream(g, k)])
        g[k]["inputs"]["filename_prefix"] = prefix + ("_sbs" if stitched else "")
    return g


def _upstream(g, nid, seen=None):
    seen = set() if seen is None else seen
    for x in g[nid]["inputs"].values():
        if isinstance(x, list) and len(x) == 2 and isinstance(x[0], str) and x[0] in g and x[0] not in seen:
            seen.add(x[0])
            _upstream(g, x[0], seen)
    return seen


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("ref_image", help="reference character image name (already uploaded)")
    p.add_argument("drive_video", help="driving video name (already uploaded)")
    p.add_argument("character")
    p.add_argument("motion")
    p.add_argument("--variant", choices=["lora", "distill"], default="lora")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefix", default="wan_animate2/out")
    a = p.parse_args()
    print(json.dumps(wan_animate2(a.ref_image, a.drive_video, a.character, a.motion, a.variant, a.seed,
                                  prefix=a.prefix), indent=1))


if __name__ == "__main__":
    main()
