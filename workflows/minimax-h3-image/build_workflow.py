#!/usr/bin/env python3
"""Build an API-format ComfyUI prompt for MiniMax-H3-Image text-to-image.

MiniMax-H3-Image (33.1B DiT, H3 architecture without the audio branch) is native
in ComfyUI since 0.45.0. Flattened from the image_minimax_h3_image_t2i template
(Comfy-Org/workflow_templates), prompt expander switched off as it ships:

  UNETLoader (minimax_h3_image_pruned_*)  -- no sigma-shift node
  CLIPLoader (qwen3vl_32b_minimax_h3_*, type minimax) -- the MiniMax-H3 encoder, unchanged
  VAELoader  (minimax_h3_image_vae_fp16)
  MiniMaxH3ImageConditioning(clip, vae, prompt, width, height) -> positive, latent
  ConditioningZeroOut(positive) as negative
  KSampler 6 steps, cfg 1, euler / simple, denoise 1  -- the distilled schedule

No CFG and no negative prompt. The model card puts the working range at ~4-20 MP
and the best results at ~16 MP; every edge is a multiple of 32 px.
"""
import argparse
import json

UNET = {"int8": "minimax_h3_image_pruned_int8_convrot.safetensors",
        "bf16": "minimax_h3_image_pruned_bf16.safetensors",
        "w4a8": "minimax_h3_image_pruned_w4a8.safetensors"}
TEXT_ENCODER = {"int8": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                "nvfp4": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "bf16": "qwen3vl_32b_minimax_h3_bf16.safetensors"}
VAE = "minimax_h3_image_vae_fp16.safetensors"

# The model card's 16 MP sizes.
SIZES_16MP = {"1:1": (4096, 4096), "4:3": (4736, 3552), "3:4": (3552, 4736),
              "3:2": (5024, 3360), "2:3": (3360, 5024), "16:9": (5472, 3072),
              "9:16": (3072, 5472), "21:9": (6272, 2688)}


def size_for(w, h, megapixels, multiple=32):
    """Scale (w, h) to ~megapixels keeping the aspect ratio, snapped to `multiple`."""
    s = (megapixels * 1e6 / (w * h)) ** 0.5
    return (max(multiple, round(w * s / multiple) * multiple),
            max(multiple, round(h * s / multiple) * multiple))


def size_16mp(w, h):
    """The card's 16 MP size when (w, h) is within 3% of one of its ratios, else
    (w, h) scaled to the same 16.8 MP area."""
    r = w / h
    label = min(SIZES_16MP, key=lambda k: abs(r - SIZES_16MP[k][0] / SIZES_16MP[k][1]))
    rw, rh = SIZES_16MP[label]
    if abs(r - rw / rh) < 0.03:
        return rw, rh
    return size_for(w, h, 4096 * 4096 / 1e6)


def build(prompt, seed, width=4096, height=4096, precision="int8", text_encoder="int8",
          filename_prefix="minimax-h3-image/t2i"):
    return {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": UNET[precision], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": TEXT_ENCODER[text_encoder], "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "5": {"class_type": "MiniMaxH3ImageConditioning",
              "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt,
                         "width": width, "height": height}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0],
                         "latent_image": ["5", 1], "seed": seed, "steps": 6, "cfg": 1.0,
                         "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage",
              "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix}},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--width", type=int, default=4096)
    p.add_argument("--height", type=int, default=4096)
    p.add_argument("--precision", choices=sorted(UNET), default="int8")
    p.add_argument("--text-encoder", choices=sorted(TEXT_ENCODER), default="int8")
    p.add_argument("--prefix", default="minimax-h3-image/t2i")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()
    if a.width % 32 or a.height % 32:
        p.error("width and height must be multiples of 32")
    js = json.dumps(build(a.prompt, a.seed, a.width, a.height, a.precision, a.text_encoder, a.prefix), indent=2)
    print(js) if a.out == "-" else open(a.out, "w").write(js + "\n")


if __name__ == "__main__":
    main()
