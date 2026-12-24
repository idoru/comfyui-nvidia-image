#!/usr/bin/env python3
"""PAN2 / FastPAN2 (native, ComfyUI 0.48.0): structured world-state caption (+ start image) -> video.

    python3 build_workflow.py caption.json [--image start.png] [--variant fast|full] > wf.json

`fast` mirrors the video_fastpan2 template (tpl/); `full` uses the model card's
reference sampler. PAN2 reads a seven-key JSON caption, not free text: see
captions.py for worked examples. Experiments: suites.py; doc: pan2.md.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from graph import G, L, finalize  # noqa: E402


PAN2 = {
    # video_fastpan2 template: 8 steps, cfg 1, VSA sparse attention (keep 10%)
    "fast": dict(unet="fastpan2_int8_convrot.safetensors", steps=8, cfg=1.0, shift=None, vsa=True),
    # model card reference sampler: 50 steps, flow shift 9, cfg 2.5. Shift 9 is already core's PAN2 default
    # (multiplier 1.0); ModelSamplingSD3 would re-apply it with SD3's 1000 multiplier and break sampling.
    "full": dict(unet="pan2_int8_convrot.safetensors", steps=50, cfg=2.5, shift=None, vsa=False),
}


def pan2(positive, negative, image=None, seconds=5.0, width=1248, height=704, variant="fast", seed=123,
         prefix="m048/pan2/out"):
    """positive / negative: the serialized seven-key world-state captions (see captions.py)."""
    cfg = PAN2[variant]
    g = G()
    unet = g.add("UNETLoader", unet_name=cfg["unet"], weight_dtype="default")
    m = unet
    if cfg["vsa"]:
        m = g.add("BlockSparseAttention", model=L(m), selection="vsa", **{"selection.keep_percent": 10.0},
                  start_percent=0.0, end_percent=1.0)
    if cfg["shift"]:
        m = g.add("ModelSamplingSD3", model=L(m), shift=cfg["shift"])
    clip = g.add("CLIPLoader", clip_name="qwen3.5_9b_int8_convrot.safetensors", type="pan2", device="default")
    vae = g.add("VAELoader", vae_name="wan2.2_vae.safetensors")
    length = 4 * -(-int(round(seconds * 24)) // 4) + 1  # template: 4 * ceil(s * 24 / 4) + 1
    lat = dict(vae=L(vae), width=width, height=height, length=length, batch_size=1)
    if image:
        lat["start_image"] = L(g.add("LoadImage", image=image))
    lat = g.add("Wan22ImageToVideoLatent", **lat)
    s = g.add("KSampler", model=L(m), positive=L(g.add("CLIPTextEncode", clip=L(clip), text=positive)),
              negative=L(g.add("CLIPTextEncode", clip=L(clip), text=negative)), latent_image=L(lat), seed=seed,
              steps=cfg["steps"], cfg=cfg["cfg"], sampler_name="euler", scheduler="simple", denoise=1.0)
    frames = g.add("VAEDecode", samples=L(s), vae=L(vae))
    g.add("SaveVideo", video=L(g.add("CreateVideo", images=L(frames), fps=24.0)), filename_prefix=prefix,
          format="auto", codec="auto")
    return finalize(g)


def main():
    import captions
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("caption", help="JSON file holding the seven-key caption")
    p.add_argument("--image", help="start image name (already uploaded)")
    p.add_argument("--variant", choices=sorted(PAN2), default="fast")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--prefix", default="pan2/out")
    a = p.parse_args()
    cap = json.load(open(a.caption))
    print(json.dumps(pan2(captions.ser(cap), captions.negative(a.seconds), image=a.image, seconds=a.seconds,
                          variant=a.variant, seed=a.seed, prefix=a.prefix), indent=1))


if __name__ == "__main__":
    main()
