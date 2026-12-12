#!/usr/bin/env python3
"""Build API-format ComfyUI prompts that upscale one still image.

One builder per method, all native ComfyUI nodes (0.45.0), all reading a file
from ComfyUI/input and writing one PNG:

  relayvsr_x2 / relayvsr_x4
      RelayVSR (Comfy-Org/RelayVSR) is a video model, but its nodes take an
      IMAGE batch, so a still is a 1-frame clip. Frame 0 is a keyframe, so the
      still gets the one diffusion step and the Flash decoder.
        LoadImage -> RelayVSRConditioning -> KSampler(1 step) -> VSRDecode
  seedvr2_3b / seedvr2_7b / seedvr2_7b_sharp
      SeedVR2 one-step restoration (Comfy-Org/SeedVR2). Mirrors the official
      utility_seedvr2_*_int8_upscale_image template: lanczos-resize to the
      target, preprocess, tiled encode, 1 step, tiled decode, colour-match.
  pid_flux1 / pid_flux2 / pid_qwenimage (+ _4step)
      PiD (Comfy-Org/PixelDiT, nvidia/PiD 1.5): a pixel-space DiT that decodes
      a VAE latent straight to 4x the latent's pixel size. Used here as an
      image upscaler by VAE-encoding the still first. Mirrors the
      utility_pid_latent_upscale_dit template (lcm, 4 steps, cfg 1).
  esrgan
      RealESRGAN_x4plus, resized to the requested factor with area if != 4.
  lanczos / bicubic
      Plain resize, for reference.
"""
import argparse
import json

UNET = {
    "relayvsr_x2": "relayvsr_x2_lightx2v_int8_convrot.safetensors",
    "relayvsr_x4": "relayvsr_x4_int8_convrot.safetensors",
    "seedvr2_3b": "seedvr2_3b_int8_convrot.safetensors",
    "seedvr2_7b": "seedvr2_7b_int8_convrot.safetensors",
    "seedvr2_7b_sharp": "seedvr2_7b_sharp_int8_convrot.safetensors",
}
RELAY_VAE = {"relayvsr_x2": "relayvsr_flash_vae_x2_fp32.safetensors",
             "relayvsr_x4": "relayvsr_flash_vae_x4_fp32.safetensors"}
# PiD: latent family -> (encoder VAE, PiDConditioning latent_format)
PID_LATENT = {"flux1": ("ae.safetensors", "flux"),
              "flux2": ("flux2-vae.safetensors", "flux"),
              "qwenimage": ("qwen_image_vae.safetensors", "qwenimage")}
# VAE spatial downscale per latent family (PiD output = 4x the latent's pixel size)
PID_VAE_DOWN = {"flux1": 8, "flux2": 16, "qwenimage": 8}
METHODS = (["relayvsr_x2", "relayvsr_x4", "seedvr2_3b", "seedvr2_7b", "seedvr2_7b_sharp", "esrgan",
            "lanczos", "bicubic"]
           + ["pid_%s%s" % (f, s) for f in PID_LATENT for s in ("", "_4step")]
           + ["k6imagesr_c%d" % c for c in range(9)])
# Kandinsky ImageSR 2.0 (kandinsky-imagesr node): the BF16 Diffusers bundle, loaded from its local
# directory (container path). "creativity" 0-8 sets the one-step start time; 4 is the default.
IMAGESR_BUNDLE = "/home/ubuntu/ComfyUI/models/kandinsky-imagesr/Kandinsky-ImageSR-2.0"


def _load(image):
    return {"1": {"class_type": "LoadImage", "inputs": {"image": image}}}


def _save(src, prefix):
    return {"99": {"class_type": "SaveImage", "inputs": {"images": src, "filename_prefix": prefix}}}


def relayvsr(image, method, seed=0, detail=1.0, prefix="upscale/relayvsr"):
    wf = _load(image)
    wf.update({
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET[method], "weight_dtype": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": RELAY_VAE[method]}},
        "5": {"class_type": "RelayVSRConditioning", "inputs": {"model": ["3", 0], "images": ["1", 0]}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "KSampler",
              "inputs": {"model": ["3", 0], "positive": ["5", 0], "negative": ["6", 0],
                         "latent_image": ["5", 1], "seed": seed, "steps": 1, "cfg": 1.0,
                         "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "8": {"class_type": "VSRDecode",
              "inputs": {"vae": ["4", 0], "samples": ["7", 0], "images": ["1", 0], "detail": detail}},
    })
    wf.update(_save(["8", 0], prefix))
    return wf


def seedvr2(image, method, factor=4, seed=0, color="lab", prefix="upscale/seedvr2"):
    wf = _load(image)
    wf.update({
        "51": {"class_type": "VAELoader", "inputs": {"vae_name": "seedvr2_ema_vae_fp16.safetensors"}},
        "52": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET[method], "weight_dtype": "default"}},
        "57": {"class_type": "ResizeImageMaskNode",
               "inputs": {"input": ["1", 0], "resize_type": "scale by multiplier",
                          "resize_type.multiplier": float(factor), "scale_method": "lanczos"}},
        "58": {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["57", 0]}},
        "48": {"class_type": "VAEEncodeTiled",
               "inputs": {"pixels": ["58", 0], "vae": ["51", 0], "tile_size": 512, "overlap": 128,
                          "temporal_size": 4096, "temporal_overlap": 8}},
        "61": {"class_type": "SeedVR2Conditioning", "inputs": {"model": ["52", 0], "vae_conditioning": ["48", 0]}},
        "54": {"class_type": "KSampler",
               "inputs": {"model": ["52", 0], "positive": ["61", 0], "negative": ["61", 1],
                          "latent_image": ["48", 0], "seed": seed, "steps": 1, "cfg": 1.0,
                          "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "55": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["54", 0], "vae": ["51", 0], "tile_size": 512, "overlap": 128,
                          "temporal_size": 4096, "temporal_overlap": 8}},
        "59": {"class_type": "SeedVR2PostProcessing",
               "inputs": {"images": ["55", 0], "original_resized_images": ["57", 0],
                          "color_correction_method": color}},
    })
    wf.update(_save(["59", 0], prefix))
    return wf


def pid(image, method, width, height, seed=0, steps=4, prefix="upscale/pid", prompt="", undistilled_steps=30):
    """width/height: size of the INPUT image (output is 4x)."""
    fam = method[len("pid_"):].replace("_4step", "")
    four = method.endswith("_4step")
    enc_vae, fmt = PID_LATENT[fam]
    unet = "pid_1.5_%s_1024_to_4096%s_int8_convrot.safetensors" % (fam, "_4step" if four else "")
    wf = _load(image)
    wf.update({
        "10": {"class_type": "VAELoader", "inputs": {"vae_name": enc_vae}},
        "11": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0], "vae": ["10", 0]}},
        "74": {"class_type": "CLIPLoader",
               "inputs": {"clip_name": "gemma_2_2b_it_elm_fp8_scaled.safetensors", "type": "pixeldit",
                          "device": "default"}},
        "85": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["74", 0], "text": prompt}},
        "81": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["85", 0]}},
        "86": {"class_type": "PiDConditioning",
               "inputs": {"positive": ["85", 0], "latent": ["11", 0], "latent_format": fmt,
                          "degrade_sigma": 0.0}},
        "82": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "84": {"class_type": "EmptyChromaRadianceLatentImage",
               "inputs": {"width": width * 4, "height": height * 4, "batch_size": 1}},
        # 4-step distilled decoders: lcm, 4 steps (template). Undistilled: euler, `undistilled_steps`.
        "76": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "lcm" if four else "euler"}},
        "77": {"class_type": "BasicScheduler",
               "inputs": {"model": ["82", 0], "scheduler": "simple", "steps": steps if four else undistilled_steps,
                          "denoise": 1.0}},
        "75": {"class_type": "SamplerCustom",
               "inputs": {"model": ["82", 0], "add_noise": True, "noise_seed": seed, "cfg": 1.0,
                          "positive": ["86", 0], "negative": ["81", 0], "sampler": ["76", 0],
                          "sigmas": ["77", 0], "latent_image": ["84", 0]}},
        "78": {"class_type": "VAELoader", "inputs": {"vae_name": "pixel_space"}},
        "79": {"class_type": "VAEDecode", "inputs": {"samples": ["75", 0], "vae": ["78", 0]}},
    })
    wf.update(_save(["79", 0], prefix))
    return wf


def esrgan(image, factor=4, prefix="upscale/esrgan", model="RealESRGAN_x4plus.pth"):
    wf = _load(image)
    wf.update({
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": model}},
        "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
    })
    out = ["3", 0]
    if factor != 4:
        wf["4"] = {"class_type": "ImageScaleBy",
                   "inputs": {"image": ["3", 0], "upscale_method": "area", "scale_by": factor / 4.0}}
        out = ["4", 0]
    wf.update(_save(out, prefix))
    return wf


def k6imagesr(image, factor=4, creativity=4, prefix="upscale/k6imagesr", transformer_weights=""):
    wf = _load(image)
    wf.update({
        "2": {"class_type": "LoadKandinskyImageSR",
              "inputs": {"model": IMAGESR_BUNDLE, "transformer_weights": transformer_weights,
                         "compile_vae_decoder": False, "compile_vae_encoder": False, "compile_dit": False,
                         "attention": "native"}},
        "3": {"class_type": "KandinskyImageSRUpscale",
              "inputs": {"imagesr_model": ["2", 0], "image": ["1", 0], "scale": "x%d" % factor,
                         "creativity": creativity}},
    })
    wf.update(_save(["3", 0], prefix))
    return wf


def resize(image, method, factor=4, prefix="upscale/resize"):
    wf = _load(image)
    wf["2"] = {"class_type": "ImageScaleBy",
               "inputs": {"image": ["1", 0], "upscale_method": method, "scale_by": float(factor)}}
    wf.update(_save(["2", 0], prefix))
    return wf


def build(method, image, factor=4, width=None, height=None, seed=0, prefix=None, **kw):
    prefix = prefix or "upscale/" + method
    if method.startswith("relayvsr"):
        return relayvsr(image, method, seed=seed, prefix=prefix, **kw)
    if method.startswith("seedvr2"):
        return seedvr2(image, method, factor=factor, seed=seed, prefix=prefix, **kw)
    if method.startswith("pid_"):
        if not (width and height):
            raise ValueError("pid needs the input width/height")
        return pid(image, method, width, height, seed=seed, prefix=prefix, **kw)
    if method.startswith("k6imagesr"):
        return k6imagesr(image, factor=factor, creativity=int(method.rsplit("_c", 1)[1]), prefix=prefix, **kw)
    if method == "esrgan":
        return esrgan(image, factor=factor, prefix=prefix, **kw)
    return resize(image, method, factor=factor, prefix=prefix)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--image", required=True, help="filename in ComfyUI/input")
    p.add_argument("--factor", type=int, default=4, help="seedvr2/esrgan/resize (relayvsr, pid: fixed)")
    p.add_argument("--width", type=int, help="input width (pid only)")
    p.add_argument("--height", type=int, help="input height (pid only)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prefix")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()
    wf = build(a.method, a.image, a.factor, a.width, a.height, a.seed, a.prefix)
    js = json.dumps(wf, indent=2)
    print(js) if a.out == "-" else open(a.out, "w").write(js + "\n")


if __name__ == "__main__":
    main()
