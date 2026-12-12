#!/usr/bin/env python3
"""API-format video upscale with SeedVR2 (one step), for comparison with RelayVSR.

Mirrors the official utility_seedvr2_3b_int8_upscale_video template with its
temporal-chunk switch off (the default): lanczos-resize every frame to the
target, SeedVR2 preprocess, tiled VAE encode (512 px tiles, 64-frame temporal
tiles, 8 overlap), one euler step, tiled decode, colour-match, source audio
passed through. RelayVSR's equivalent is ../relayvsr/build_workflow.py.

Host-RAM note: like RelayVSR, decoded frames are float32 on the CPU; x2 of a
124-frame 864x480 clip is ~2.5 GiB per copy and the graph holds several.
"""
import argparse
import json

UNET = {"3b": "seedvr2_3b_int8_convrot.safetensors", "7b": "seedvr2_7b_int8_convrot.safetensors",
        "7b_sharp": "seedvr2_7b_sharp_int8_convrot.safetensors"}


K6_BUNDLE = "Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"


def k6vsr(video, scale="2x", seed=42, nabla=False, tiles_batch_size=1, overlap=0.2, target="none", prefix="k6vsr/vsr"):
    """Kandinsky 6.0 VSR 2.0 (kandinsky6-sr node), as its bundled template: latent-upscaler route,
    2 distilled evaluations per tile, Hann-blended tiles, source fps/audio passed through.
    scale: 2x, 2.25x or 4x (the 4x latent-upscaler entry for 4x, 2x otherwise)."""
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": video}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "UNETLoader",
              "inputs": {"unet_name": K6_BUNDLE + "/transformer/diffusion_pytorch_model.safetensors",
                         "weight_dtype": "default"}},
        "7": {"class_type": "Kandinsky6SRVAELoader",
              "inputs": {"kvae_checkpoint": K6_BUNDLE + "/vae/diffusion_pytorch_model.safetensors"}},
        "8": {"class_type": "Kandinsky6LatentUpscalerLoader",
              "inputs": {"latent_upscaler_checkpoint": K6_BUNDLE + "/latent_upscaler/diffusion_pytorch_model.safetensors",
                         "target_scale": "4x" if scale == "4x" else "2x"}},
        "4": {"class_type": "Kandinsky6VSRUpscale",
              "inputs": {"sr_model": ["3", 0], "sr_vae": ["7", 0], "images": ["2", 0], "seed": seed, "steps": 5,
                         "tiles_batch_size": tiles_batch_size, "scale": scale, "overlap": overlap,
                         "frame_rate": ["2", 2], "target_resolution": target, "latent_upscaler": ["8", 0],
                         "audio": ["2", 1], "use_nabla": nabla}},
        "5": {"class_type": "CreateVideo", "inputs": {"images": ["4", 0], "audio": ["4", 2], "fps": ["4", 1]}},
        "6": {"class_type": "SaveVideo",
              "inputs": {"video": ["5", 0], "filename_prefix": prefix, "format": "auto", "format.codec": "auto"}},
    }


def build(video, size="3b", factor=2, seed=0, color="lab", prefix="seedvr2/vsr"):
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": video}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET[size], "weight_dtype": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "seedvr2_ema_vae_fp16.safetensors"}},
        "5": {"class_type": "ResizeImageMaskNode",
              "inputs": {"input": ["2", 0], "resize_type": "scale by multiplier",
                         "resize_type.multiplier": float(factor), "scale_method": "lanczos"}},
        "6": {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["5", 0]}},
        "7": {"class_type": "VAEEncodeTiled",
              "inputs": {"pixels": ["6", 0], "vae": ["4", 0], "tile_size": 512, "overlap": 128,
                         "temporal_size": 64, "temporal_overlap": 8}},
        "8": {"class_type": "SeedVR2Conditioning", "inputs": {"model": ["3", 0], "vae_conditioning": ["7", 0]}},
        "9": {"class_type": "KSampler",
              "inputs": {"model": ["3", 0], "positive": ["8", 0], "negative": ["8", 1], "latent_image": ["7", 0],
                         "seed": seed, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                         "denoise": 1.0}},
        "10": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["9", 0], "vae": ["4", 0], "tile_size": 512, "overlap": 128,
                          "temporal_size": 64, "temporal_overlap": 8}},
        "11": {"class_type": "SeedVR2PostProcessing",
               "inputs": {"images": ["10", 0], "original_resized_images": ["5", 0], "color_correction_method": color}},
        "12": {"class_type": "CreateVideo", "inputs": {"images": ["11", 0], "audio": ["2", 1], "fps": ["2", 2]}},
        "13": {"class_type": "SaveVideo",
               "inputs": {"video": ["12", 0], "filename_prefix": prefix, "format": "auto", "format.codec": "auto"}},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, help="filename in ComfyUI/input")
    p.add_argument("--size", choices=sorted(UNET), default="3b")
    p.add_argument("--factor", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prefix", default="seedvr2/vsr")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()
    js = json.dumps(build(a.video, a.size, a.factor, a.seed, prefix=a.prefix), indent=2)
    print(js) if a.out == "-" else open(a.out, "w").write(js + "\n")


if __name__ == "__main__":
    main()
