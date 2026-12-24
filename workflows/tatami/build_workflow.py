#!/usr/bin/env python3
"""Comfy Tatami (native, ComfyUI 0.49.2): texture image -> PBR maps, and text -> texture -> PBR maps.

    python3 build_workflow.py image sandstone.png [--no-seamless] [--maps basecolor,normal] > wf.json
    python3 build_workflow.py text "Seamless tileable texture, ..." > wf.json

Mirrors the Comfy-Org templates image_tatami_i2mat and image_tatami_t2mat (workflow_templates
0.11.139). One Qwen-Image-Edit-2509 int8 base, wrapped by SeamlessTiling and ModelSamplingAuraFlow
(shift 1.73, img_to_img_velocity), then one LoRA per map. Each map is a single noise-free euler step
from sigma 0.5 on the VAE-encoded input, using the Marigold v2 VAE and conditioning of the map's base
task:

    basecolor, roughness  albedo VAE + albedo conditioning
    height, ao            depth (log, stage 2) VAE + depth conditioning
    normal                normals VAE + normals conditioning

basecolor, height and normal go through MarigoldV2PostProcess; roughness and AO are decoded as grey
images. text adds the template's MiniMax-H3-Image front end: a seamless 2048 px texture, 6 steps,
cfg 1. Experiments: suites.py; doc: tatami.md.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from graph import G, L, finalize  # noqa: E402

BASE = "qwen_image_edit_2509_int8_convrot.safetensors"
SHIFT = 1.73
SIGMAS = "0.5, 0"
# map -> (LoRA, Marigold task, post-process or None, SaveImageAdvanced bit depth, channels)
MAPS = {
    "basecolor": ("comfy_tatami_basecolor.safetensors", "albedo", "albedo", "8-bit", "auto"),
    "normal": ("comfy_tatami_normal.safetensors", "normals", "normals", "8-bit", "auto"),
    "height": ("comfy_tatami_height.safetensors", "depth", "depth", "16-bit", "grayscale (1 channel)"),
    "roughness": ("comfy_tatami_roughness.safetensors", "albedo", None, "8-bit", "grayscale (1 channel)"),
    "ao": ("comfy_tatami_ao.safetensors", "depth", None, "8-bit", "grayscale (1 channel)"),
}
TASK = {"albedo": ("marigold_v2_albedo_vae.safetensors", "marigold_v2_albedo_conditioning.safetensors"),
        "depth": ("marigold_v2_depth_log_stage2_vae.safetensors", "marigold_v2_depth_conditioning.safetensors"),
        "normals": ("marigold_v2_normals_vae.safetensors", "marigold_v2_normals_conditioning.safetensors")}

# MiniMax-H3-Image front end of image_tatami_t2mat
H3_UNET = "minimax_h3_image_pruned_int8_convrot.safetensors"
H3_TE = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
H3_VAE = "minimax_h3_image_vae_fp16.safetensors"
T2MAT_SEED = 662572492757660
T2MAT_PROMPT = (
    "Seamless tileable texture, flat top-down orthographic view of a lush tropical forest floor completely covered in "
    "dense low vegetation with no bare ground showing, short tufts of fine grass, small fern fronds 10 to 25 cm long with "
    "finely divided leaflets and broad glossy tropical leaves 5 to 20 cm across in rounded, heart-shaped and split forms, "
    "all overlapping at different angles over cushions of velvety moss, in deep emerald, bright lime and dark bluish green "
    "with yellow-green new growth, with visible leaf veins, a few fallen brown leaves and thin twigs caught between the "
    "plants, small clusters of tiny mushrooms 1 to 3 cm across with pale cream and tan caps poking through the moss, fine "
    "water droplets on some leaves and deep dark shadowed gaps between the foliage, even soft lighting, no vignette, no "
    "perspective, photorealistic, highly detailed.")


def _save(g, img, prefix, bit_depth="8-bit", channels="auto"):
    g.add("SaveImageAdvanced", images=L(img), filename_prefix=prefix, format="png",
          **{"format.bit_depth": bit_depth, "format.input_color_space": "sRGB", "format.channels": channels})


def _materials(g, pixels, prefix, maps=tuple(MAPS), seamless=True):
    """The template's PBR half: every requested map from one IMAGE output `pixels`."""
    base = g.add("UNETLoader", unet_name=BASE, weight_dtype="default")
    model = g.add("SeamlessTiling", model=L(base), tile_x=seamless, tile_y=seamless)
    model = g.add("ModelSamplingAuraFlow", model=L(model), shift=SHIFT, sampling="img_to_img_velocity")
    noise = g.add("DisableNoise")
    sampler = g.add("KSamplerSelect", sampler_name="euler")
    sigmas = g.add("ManualSigmas", sigmas=SIGMAS)
    task_nodes = {}
    for m in maps:
        lora, task, post, depth, ch = MAPS[m]
        if task not in task_nodes:
            vae_name, cond_name = TASK[task]
            vae = g.add("SeamlessTilingVAE", vae=L(g.add("VAELoader", vae_name=vae_name)), tile_x=seamless, tile_y=seamless)
            cond = g.add("ConditioningLoader", conditioning_name=cond_name)
            lat = g.add("VAEEncode", pixels=pixels, vae=L(vae))
            task_nodes[task] = (vae, cond, lat)
        vae, cond, lat = task_nodes[task]
        mm = g.add("LoraLoaderModelOnly", model=L(model), lora_name=lora, strength_model=1.0)
        guider = g.add("BasicGuider", model=L(mm), conditioning=L(cond))
        out = g.add("SamplerCustomAdvanced", noise=L(noise), guider=L(guider), sampler=L(sampler), sigmas=L(sigmas),
                    latent_image=L(lat))
        img = g.add("VAEDecode", samples=L(out), vae=L(vae))
        if post:
            img = g.add("MarigoldV2PostProcess", image=L(img), prediction=post)
        _save(g, img, "%s_%s" % (prefix, m), depth, ch)


def image_to_material(image, prefix="tatami/out", maps=tuple(MAPS), seamless=True, resize=None):
    """image_tatami_i2mat. `resize` (px) scales the input's longer side to that first (lanczos, keeping the
    aspect ratio) for the resolution ablation; the template feeds the image as it is."""
    g = G()
    img = g.add("LoadImage", image=image)
    if resize:
        img = g.add("ImageScaleToMaxDimension", image=L(img), upscale_method="lanczos", largest_size=resize)
    _materials(g, L(img), prefix, maps, seamless)
    return finalize(g)


def texture(prompt, prefix="tatami/tex", size=2048, seed=T2MAT_SEED, steps=6, seamless=True, width=None, height=None):
    """The MiniMax-H3-Image front end of image_tatami_t2mat alone: a seamless texture."""
    g = G()
    img = _texture(g, prompt, size, seed, steps, seamless, width, height)
    g.add("SaveImage", images=img, filename_prefix=prefix)
    return finalize(g)


def _texture(g, prompt, size, seed, steps, seamless, width=None, height=None):
    unet = g.add("UNETLoader", unet_name=H3_UNET, weight_dtype="default")
    model = g.add("SeamlessTiling", model=L(unet), tile_x=seamless, tile_y=seamless)
    clip = g.add("CLIPLoader", clip_name=H3_TE, type="minimax", device="default")
    cond = g.add("MiniMaxH3ImageConditioning", clip=L(clip), prompt=prompt, width=width or size, height=height or size)
    neg = g.add("ConditioningZeroOut", conditioning=L(cond))
    lat = g.add("KSampler", model=L(model), positive=L(cond), negative=L(neg), latent_image=L(cond, 1), seed=seed,
                steps=steps, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    vae = g.add("SeamlessTilingVAE", vae=L(g.add("VAELoader", vae_name=H3_VAE)), tile_x=seamless, tile_y=seamless)
    return L(g.add("VAEDecode", samples=L(lat), vae=L(vae)))


def text_to_material(prompt=T2MAT_PROMPT, prefix="tatami/t2mat", size=2048, seed=T2MAT_SEED, steps=6):
    """image_tatami_t2mat in one graph: the texture (saved as <prefix>_texture) and its five maps."""
    g = G()
    img = _texture(g, prompt, size, seed, steps, True)
    g.add("SaveImage", images=img, filename_prefix=prefix + "_texture")
    _materials(g, img, prefix)
    return finalize(g)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="mode", required=True)
    a1 = sub.add_parser("image", help="texture image (already uploaded) -> PBR maps")
    a1.add_argument("image")
    a1.add_argument("--no-seamless", action="store_true", help="for an image that does not tile")
    a1.add_argument("--maps", default=",".join(MAPS))
    a1.add_argument("--resize", type=int)
    a2 = sub.add_parser("text", help="prompt -> seamless texture -> PBR maps")
    a2.add_argument("prompt", nargs="?", default=T2MAT_PROMPT)
    a2.add_argument("--seed", type=int, default=T2MAT_SEED)
    for a in (a1, a2):
        a.add_argument("--prefix", default="tatami/out")
    a = p.parse_args()
    if a.mode == "image":
        wf = image_to_material(a.image, a.prefix, tuple(a.maps.split(",")), not a.no_seamless, a.resize)
    else:
        wf = text_to_material(a.prompt, a.prefix, seed=a.seed)
    print(json.dumps(wf, indent=1))


if __name__ == "__main__":
    main()
