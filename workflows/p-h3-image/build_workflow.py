#!/usr/bin/env python3
"""Build an API-format ComfyUI prompt for P-H3-Image (Pruna AI) text-to-image / edit.

P-H3-Image is a MiniMax-H3-derived still-image model, native in ComfyUI since
0.44.0. Flattened from PrunaAI/P-H3-Image-Comfy's workflows/:

  UNETLoader (p-h3-image_*) -> ModelSamplingMiniMaxH3 1.0/1.0
  CLIPLoader (p-h3-image_text_encoder_*, type minimax)
  VAELoader  (p-h3-image_vae_*)
  PH3ImageConditioning(clip, vae, prompt, width, height[, image_1..9])
  ManualSigmas (the 8-step grid) + BasicGuider + euler + SamplerCustomAdvanced

No CFG and no negative prompt. The optional prompt upsampler (Qwen3.5-9B, loaded
as CLIPLoader type minimax) runs on TextGenerate with greedy decoding and
thinking on, fed "Aspect ratio: W:H\\nRequest: ..." -- only useful for short
requests; already-detailed prompts go in verbatim (upsample=False).
"""
import argparse
import json

UNET = {"int8": "p-h3-image_int8_convrot.safetensors",
        "bf16": "p-h3-image_bf16.safetensors",
        "w4a8": "p-h3-image_w4a8.safetensors"}
TEXT_ENCODER = {"int8": "p-h3-image_text_encoder_int8_convrot.safetensors",
                "bf16": "p-h3-image_text_encoder_bf16.safetensors",
                "w4a8": "p-h3-image_text_encoder_w4a8.safetensors"}
UPSAMPLER = "p-h3-image_prompt_upsampler_bf16.safetensors"
VAE = "p-h3-image_vae_bf16.safetensors"
SIGMAS = "1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0"

# The model card's recommended 8 MP sizes (multiples of 32).
SIZES_8MP = {"1:1": (2912, 2912), "4:3": (3360, 2496), "3:4": (2496, 3360),
             "3:2": (3552, 2368), "2:3": (2368, 3552), "16:9": (3872, 2176),
             "9:16": (2176, 3872)}


def aspect_label(w, h):
    """Nearest of the upsampler's supported aspect ratios."""
    r = w / h
    return min(SIZES_8MP, key=lambda k: abs(r - eval(k.replace(":", "/"))))


def size_for(w, h, megapixels=8.0, multiple=32):
    """Scale (w, h) to ~megapixels keeping the aspect ratio, snapped to `multiple`."""
    s = (megapixels * 1e6 / (w * h)) ** 0.5
    return (max(multiple, round(w * s / multiple) * multiple),
            max(multiple, round(h * s / multiple) * multiple))


def size_8mp(w, h):
    """The card's recommended 8 MP size when the aspect ratio is one of its seven,
    else (w, h) scaled to the same 8.48 MP area."""
    label = aspect_label(w, h)
    rw, rh = SIZES_8MP[label]
    if abs(w / h - rw / rh) < 0.03:
        return rw, rh
    return size_for(w, h, 2912 * 2912 / 1e6)


def build(prompt, seed, width=2912, height=2912, precision="int8", upsample=False,
          filename_prefix="p-h3-image/t2i", edit_images=(), vae=VAE):
    te = TEXT_ENCODER[precision]
    wf = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": UNET[precision], "weight_dtype": "default"}},
        "2": {"class_type": "MiniMaxH3SigmaShift",
              "inputs": {"model": ["1", 0], "shift_video": 1.0, "shift_audio": 1.0}},
        "3": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": te, "type": "minimax", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "6": {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "9": {"class_type": "BasicGuider",
              "inputs": {"model": ["2", 0], "conditioning": ["5", 0]}},
        "10": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["8", 0], "guider": ["9", 0], "sampler": ["7", 0],
                          "sigmas": ["6", 0], "latent_image": ["5", 1]}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["4", 0]}},
        "12": {"class_type": "SaveImage",
               "inputs": {"images": ["11", 0], "filename_prefix": filename_prefix}},
    }
    cond = {"clip": ["3", 0], "vae": ["4", 0], "prompt": prompt,
            "width": width, "height": height}
    for i, name in enumerate(edit_images, 1):
        wf["30%d" % i] = {"class_type": "LoadImage", "inputs": {"image": name}}
        cond["images.image_%d" % i] = ["30%d" % i, 0]
    if upsample:
        if edit_images:
            raise ValueError("upsampling edits needs the <Picture N> template; not wired here")
        wf["20"] = {"class_type": "CLIPLoader",
                    "inputs": {"clip_name": UPSAMPLER, "type": "minimax", "device": "default"}}
        wf["21"] = {"class_type": "TextGenerate",
                    "inputs": {"clip": ["20", 0],
                               "prompt": "Aspect ratio: %s\nRequest: %s" % (aspect_label(width, height), prompt),
                               "max_length": 2048, "sampling_mode": "off", "thinking": True,
                               "use_default_template": True, "mtp": "auto"}}
        wf["22"] = {"class_type": "PreviewAny",
                    "inputs": {"source": ["21", 0]}}
        cond["prompt"] = ["21", 0]
    wf["5"] = {"class_type": "PH3ImageConditioning", "inputs": cond}
    return wf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--width", type=int, default=2912)
    p.add_argument("--height", type=int, default=2912)
    p.add_argument("--precision", choices=sorted(UNET), default="int8")
    p.add_argument("--upsample", action="store_true", help="run the prompt upsampler first")
    p.add_argument("--edit-image", action="append", default=[],
                   help="image_1 is edited, later ones are references (ComfyUI input names)")
    p.add_argument("--prefix", default="p-h3-image/t2i")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()
    if a.width % 32 or a.height % 32:
        p.error("width and height must be multiples of 32")
    wf = build(a.prompt, a.seed, a.width, a.height, a.precision, a.upsample, a.prefix,
               a.edit_image)
    js = json.dumps(wf, indent=2)
    print(js) if a.out == "-" else open(a.out, "w").write(js + "\n")


if __name__ == "__main__":
    main()
