#!/usr/bin/env python3
"""Ideogram 4.6 dev (native, ComfyUI 0.48.0): text-to-image and reference edits.

    python3 build_workflow.py "a ginger cat in a wizard hat" [--width 1024 --height 1024] > wf.json

Mirrors the official image_ideogram_4.6 templates (workflow_templates 0.11.13x):
Magic Prompt (Qwen3-VL-8B + LoRA) expands the prompt into Ideogram's JSON caption,
12 steps euler on the Ideogram4 scheduler, and Snapback restores unchanged regions
after an edit. Experiments: suites.py; doc: ideogram_4.6.md.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from graph import G, L, finalize  # noqa: E402


IDEO_UNET = {"int8": "ideogram_4.6_int8_convrot.safetensors", "bf16": "ideogram_4.6_bf16.safetensors"}
IDEO_TE = "qwen3vl_8b_int8_convrot.safetensors"
IDEO_LORA = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"


def ideogram(prompt, width=1024, height=1024, refs=(), magic=True, caption=None, model="int8", seed=42,
             mp_seed=42, steps=12, snapback=True, prefix="m048/ideogram/out"):
    """Text-to-image (no refs) or edit (refs[0] is the image being edited, all sides multiples of 32).

    magic: run Ideogram 4.6 Magic Prompt (Qwen3-VL-8B + LoRA) to expand `prompt` into the JSON
    caption, as the templates do by default. caption: a ready caption (JSON string) to encode
    directly, bypassing Magic Prompt (used to re-render an edited caption). The caption that was
    sampled is recorded by a PreviewAny node so it lands in /history.
    """
    g = G()
    unet = g.add("UNETLoader", unet_name=IDEO_UNET[model], weight_dtype="default")
    clip = g.add("CLIPLoader", clip_name=IDEO_TE, type="ideogram4", device="default")
    vae = g.add("VAELoader", vae_name="flux2-vae.safetensors")
    imgs = [g.add("LoadImage", image=r) for r in refs]
    if caption is not None:
        text = caption
    elif magic:
        lora = g.add("LoraLoader", model=L(unet), clip=L(clip), lora_name=IDEO_LORA, strength_model=0.0,
                     strength_clip=1.0)
        mp = dict(clip=L(lora, 1), prompt=prompt, seed=mp_seed, max_length=8192, temperature=0.7, top_k=20,
                  top_p=0.8)
        if imgs:
            mp.update({"images.image%d" % (i + 1): L(im) for i, im in enumerate(imgs)})
        else:
            mp.update(width=width, height=height)
        text = L(g.add("Ideogram46MagicPrompt", **mp))
    else:
        text = prompt
    g.add("PreviewAny", source=text)
    cond = g.add("CLIPTextEncode", clip=L(clip), text=text)
    if imgs:
        rml = g.add("ReferenceMultiLatent", positive=L(cond), vae=L(vae), resolution="keep resolution",
                    **{"images.image%d" % i: L(im) for i, im in enumerate(imgs)})
        conditioning, latent = L(rml, 0), L(rml, 2)
    else:
        conditioning = L(cond)
        latent = L(g.add("EmptyFlux2LatentImage", width=width, height=height, batch_size=1))
    sig = g.add("Ideogram4Scheduler", steps=steps, width=width, height=height, mu=1.25, std=2.25, alpha=0.25)
    s = g.add("SamplerCustomAdvanced", noise=L(g.add("RandomNoise", noise_seed=seed)),
              guider=L(g.add("BasicGuider", model=L(unet), conditioning=conditioning)),
              sampler=L(g.add("KSamplerSelect", sampler_name="euler")), sigmas=L(sig), latent_image=latent)
    img = g.add("VAEDecode", samples=L(s, 0), vae=L(vae))
    if imgs and snapback:
        g.add("SaveImage", images=L(img), filename_prefix=prefix + "_raw")
        img = g.add("Ideogram46Snapback", image=L(img), reference=L(imgs[0]), change_threshold=15.0, blur=8.0,
                    feather=60.0, shade_match=True)
    g.add("SaveImage", images=L(img), filename_prefix=prefix)
    return finalize(g)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("prompt")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--ref", action="append", default=[], help="input image name (edit); repeatable")
    p.add_argument("--no-magic", action="store_true", help="encode the prompt as is, no Magic Prompt")
    p.add_argument("--model", choices=sorted(IDEO_UNET), default="int8")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prefix", default="ideogram/out")
    a = p.parse_args()
    print(json.dumps(ideogram(a.prompt, a.width, a.height, refs=a.ref, magic=not a.no_magic, model=a.model,
                              seed=a.seed, mp_seed=a.seed, prefix=a.prefix), indent=1))


if __name__ == "__main__":
    main()
