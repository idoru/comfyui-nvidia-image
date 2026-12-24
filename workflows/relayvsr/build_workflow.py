#!/usr/bin/env python3
"""Build an API-format ComfyUI prompt for RelayVSR video super-resolution (x2 / x4).

RelayVSR (kopper/RelayVSR, x2 via lightx2v) is a one-step Wan2.2-based video
upscaler, native in ComfyUI since master commit 2f89433 (#17511):

  LoadVideo -> GetVideoComponents ----------------------------+--> (audio) CreateVideo
                 | images                                     |
  UNETLoader (relayvsr_xN) -> RelayVSRConditioning(model, images) -> positive, latent
                 -> 1 step, cfg 1 -> VSRDecode(vae=relayvsr_flash_vae_xN, images, detail)

Only every 15th frame (a "keyframe") goes through the diffusion model; the Flash
decoder reads the low-quality frames and restores all of them. The model and
the Flash decoder must be the same factor. The source soundtrack is passed
through untouched.

Host-RAM note: decoded frames are float32 on the CPU. A 124-frame clip is
~12 bytes/px/frame, so x4 of 1344x768 is ~25 GiB -- too much for this 31 GiB
host. Keep x4 to <= ~864x480 sources and use x2 above that.
"""
import argparse
import json

FACTORS = {
    2: ("relayvsr_x2_lightx2v_int8_convrot.safetensors", "relayvsr_flash_vae_x2_fp32.safetensors"),
    4: ("relayvsr_x4_int8_convrot.safetensors", "relayvsr_flash_vae_x4_fp32.safetensors"),
}


def build(video, factor=4, seed=0, detail=1.0, fps=24, filename_prefix="relayvsr/vsr",
          sampler="euler", scheduler="simple"):
    unet, vae = FACTORS[factor]
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": video}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "5": {"class_type": "RelayVSRConditioning", "inputs": {"model": ["3", 0], "images": ["2", 0]}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "KSampler",
              "inputs": {"model": ["3", 0], "positive": ["5", 0], "negative": ["6", 0],
                         "latent_image": ["5", 1], "seed": seed, "steps": 1, "cfg": 1.0,
                         "sampler_name": sampler, "scheduler": scheduler, "denoise": 1.0}},
        "8": {"class_type": "VSRDecode",
              "inputs": {"vae": ["4", 0], "samples": ["7", 0], "images": ["2", 0], "detail": detail}},
        "9": {"class_type": "CreateVideo",
              "inputs": {"images": ["8", 0], "audio": ["2", 1], "fps": fps}},
        "10": {"class_type": "SaveVideo",
               "inputs": {"video": ["9", 0], "filename_prefix": filename_prefix,
                          "format": "auto", "codec": "auto"}},
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True, help="filename in ComfyUI/input")
    p.add_argument("--factor", type=int, choices=sorted(FACTORS), default=4)
    p.add_argument("--detail", type=float, default=1.0)
    p.add_argument("--fps", type=float, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prefix", default="relayvsr/vsr")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()
    wf = build(a.video, a.factor, a.seed, a.detail, a.fps, a.prefix)
    js = json.dumps(wf, indent=2)
    print(js) if a.out == "-" else open(a.out, "w").write(js + "\n")


if __name__ == "__main__":
    main()
