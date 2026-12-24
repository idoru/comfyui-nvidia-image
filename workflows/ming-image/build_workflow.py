#!/usr/bin/env python3
"""Ming-Image 0.1 / 0.2 (native, ComfyUI 0.48.0): Design text-to-image and Design-Layer decomposition.

    python3 build_workflow.py t2i "a landing page for ..." [--version 0.2] > wf.json
    python3 build_workflow.py layers poster.png --spec-file spec.txt --layers 6 --width 896 --height 1088 > wf.json

ming_t2i mirrors image_ming_image_01_design_t2i (enhancer off); ming_layers has no
template and follows the model card. Experiments: suites.py; doc: ming_image.md.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from graph import G, L, finalize  # noqa: E402


MING_VAE = "ming_image_vae_bf16.safetensors"


def _ming_models(g, version, layer):
    kind = "design_layer" if layer else "design"
    unet = g.add("UNETLoader", unet_name="ming_image_%s_%s_int8_convrot.safetensors" % (version, kind),
                 weight_dtype="default")
    te = "ming_image_%s_ling_mini_2.0%s_int8_convrot.safetensors" % (version, "_layer" if layer else "")
    clip = g.add("CLIPLoader", clip_name=te, type="qwen_image", device="default")
    vae = g.add("VAELoader", vae_name=MING_VAE)
    return unet, clip, vae


def _ming_model_chain(g, unet, width, height):
    # template: ModelAttentionBackend(comfy kitchen) -> ModelSamplingFlux(1.15, 0.5, w, h)
    m = g.add("ModelAttentionBackend", model=L(unet), attention="comfy kitchen attention")
    return g.add("ModelSamplingFlux", model=L(m), max_shift=1.15, base_shift=0.5, width=width, height=height)


def ming_t2i(prompt, version="0.2", width=2048, height=2048, seed=43, steps=12, prefix="m048/ming/out"):
    """image_ming_image_01_design_t2i (enhancer off): 12 steps euler, cfg 1, BasicGuider."""
    g = G()
    unet, clip, vae = _ming_models(g, version, layer=False)
    m = _ming_model_chain(g, unet, width, height)
    cond = g.add("CLIPTextEncode", clip=L(clip), text=prompt)
    sig = g.add("BasicScheduler", model=L(m), scheduler="simple", steps=steps, denoise=1.0)
    s = g.add("SamplerCustomAdvanced", noise=L(g.add("RandomNoise", noise_seed=seed)),
              guider=L(g.add("BasicGuider", model=L(m), conditioning=L(cond))),
              sampler=L(g.add("KSamplerSelect", sampler_name="euler")), sigmas=L(sig),
              latent_image=L(g.add("EmptyLatentImage", width=width, height=height, batch_size=1)))
    g.add("SaveImage", images=L(g.add("VAEDecode", samples=L(s, 0), vae=L(vae))), filename_prefix=prefix)
    return finalize(g)


def ming_layers(image, spec, layers, width, height, version="0.2", seed=43, steps=12, cfg=2.0,
                prefix="m048/ming_layers/out"):
    """Design-Layer decomposition (no Comfy template; follows the model card: 12 steps, CFG 2.0).

    The latent holds layers+1 frames (frame 0 = the composite, then Layer 1 front-most ... Layer N
    background), built like Qwen-Image-Layered's; each frame is decoded on its own by the 4-channel
    (RGBA) Ming VAE. `image` is scaled (center crop) to width x height, multiples of 16, about 1 MP.
    """
    g = G()
    unet, clip, vae = _ming_models(g, version, layer=True)
    m = _ming_model_chain(g, unet, width, height)
    img = g.add("ImageScale", image=L(g.add("LoadImage", image=image)), upscale_method="lanczos",
                width=width, height=height, crop="center")  # no-op when already at the working size
    pos = g.add("TextEncodeMingImageEdit", clip=L(clip), vae=L(vae), prompt=spec, **{"images.image_1": L(img)})
    neg = g.add("TextEncodeMingImageEdit", clip=L(clip), vae=L(vae), prompt="", **{"images.image_1": L(img)})
    lat = g.add("EmptyQwenImageLayeredLatentImage", width=width, height=height, layers=layers, batch_size=1)
    sig = g.add("BasicScheduler", model=L(m), scheduler="simple", steps=steps, denoise=1.0)
    s = g.add("SamplerCustomAdvanced", noise=L(g.add("RandomNoise", noise_seed=seed)),
              guider=L(g.add("CFGGuider", model=L(m), positive=L(pos), negative=L(neg), cfg=cfg)),
              sampler=L(g.add("KSamplerSelect", sampler_name="euler")), sigmas=L(sig), latent_image=L(lat))
    frames = g.add("LatentCutToBatch", samples=L(s, 0), dim="t", slice_size=1)
    g.add("SaveImage", images=L(g.add("VAEDecode", samples=L(frames), vae=L(vae))), filename_prefix=prefix)
    return finalize(g)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=["t2i", "layers"])
    p.add_argument("text", help="t2i: the prompt; layers: the input image name (already uploaded)")
    p.add_argument("--spec-file", help="layers: the decomposition spec")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--version", choices=["0.1", "0.2"], default="0.2")
    p.add_argument("--width", type=int, default=2048)
    p.add_argument("--height", type=int, default=2048)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--prefix", default="ming/out")
    a = p.parse_args()
    if a.mode == "t2i":
        wf = ming_t2i(a.text, a.version, a.width, a.height, seed=a.seed, prefix=a.prefix)
    else:
        wf = ming_layers(a.text, open(a.spec_file).read().strip(), a.layers, a.width, a.height, a.version,
                         seed=a.seed, prefix=a.prefix)
    print(json.dumps(wf, indent=1))


if __name__ == "__main__":
    main()
