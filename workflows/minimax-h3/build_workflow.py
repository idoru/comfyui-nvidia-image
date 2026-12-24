#!/usr/bin/env python3
"""Build an API-format ComfyUI prompt for the MiniMax H3 video templates.

Covers all three local H3 tasks, flattened out of the shipped UI templates:

  t2v  <- video_minimax_h3_t2v   prompt only
  i2v  <- video_minimax_h3_i2v   prompt + first_frame (and optional last_frame)
  r2v  <- video_minimax_h3_r2v   prompt + <Picture i>/<Video k>/<Audio j> references

t2v and i2v share the *fl2va* UNET and the `MiniMaxH3ImageToVideo` conditioner.
r2v is a DIFFERENT CHECKPOINT -- *ref2va* -- driving `MiniMaxH3ReferenceToVideo`,
which additionally needs the audio VAE (it encodes reference audio) and takes its
reference slots as dotted autogrow keys (`ref_images.ref_image_0`, ...).
"""
import argparse
import json
import sys

UNET_FL2VA = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"   # t2v / i2v
UNET_REF2VA = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"  # r2v
CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
FPS = 24

MAX_REF_IMAGES = 9
MAX_REF_VIDEOS = 3
MAX_REF_AUDIOS = 3


def snap_length(seconds, fps=FPS):
    """Replicates the template's ComfyMathExpression node:
    max(5, round(a*24)) + (5 - (max(5, round(a*24)) % 17)) % 17
    i.e. snap the frame count up onto the model's 17k+5 grid."""
    n = max(5, round(seconds * fps))
    return n + (5 - (n % 17)) % 17


def build(prompt, seed, width=864, height=480, length=124, steps=20,
          sampler="res_multistep", scheduler="simple", denoise=1.0,
          filename_prefix="video/MiniMax_H3", mode="t2v",
          first_frame=None, last_frame=None,
          ref_images=(), ref_videos=(), ref_audios=(),
          ref_video_audio=False, ref_image_size="match", unet=None, sol="off", liteca=None):
    if mode not in ("t2v", "i2v", "r2v"):
        raise ValueError("mode must be t2v, i2v or r2v")
    if sol not in ("off", "exact", "sol"):
        raise ValueError("sol must be off, exact or sol")
    if unet is None:
        unet = UNET_REF2VA if mode == "r2v" else UNET_FL2VA
    # ComfyUI-Sol-H3 patches the MODEL between the loader and its consumers:
    # "exact" is the exact affine-fusion runtime, "sol" adds approximate Sol-Attn.
    model = ["6", 0] if sol == "off" else ["7", 0]
    # LiteCa feature caching (nodes/liteca_h3): a dict of LiteCaH3 inputs, {} for the paper's H3 defaults.
    if liteca is not None:
        if mode != "t2v" or sol != "off":
            raise ValueError("liteca supports t2v without Sol-H3")
        model = ["8", 0]

    wf = {
        "6": {"class_type": "UNETLoader",
              "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "13": {"class_type": "CLIPLoader",
               "inputs": {"clip_name": CLIP, "type": "minimax", "device": "default"}},
        "11": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "24": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "15": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "17": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler}},
        "9": {"class_type": "BasicScheduler",
              "inputs": {"model": model, "scheduler": scheduler,
                         "steps": steps, "denoise": denoise}},
        "16": {"class_type": "BasicGuider",
               "inputs": {"model": model, "conditioning": ["104", 0]}},
        "14": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["15", 0], "guider": ["16", 0],
                          "sampler": ["17", 0], "sigmas": ["9", 0],
                          "latent_image": ["104", 1]}},
        "10": {"class_type": "VAEDecode",
               "inputs": {"samples": ["14", 0], "vae": ["11", 0]}},
        "23": {"class_type": "VAEDecodeAudio",
               "inputs": {"samples": ["14", 0], "vae": ["24", 0]}},
        "91": {"class_type": "CreateVideo",
               "inputs": {"images": ["10", 0], "audio": ["23", 0],
                          "fps": FPS, "bit_depth": 8}},
        "92": {"class_type": "SaveVideo",
               "inputs": {"video": ["91", 0], "filename_prefix": filename_prefix,
                          "format": "auto", "codec": "auto"}},
    }

    if liteca is not None:
        wf["8"] = {"class_type": "LiteCaH3",
                   "inputs": {"model": ["6", 0], **{"gate_rank": 3, "warmup_steps": 8, "refresh_interval": 5,
                                                    "forecast": "taylor", "max_order": 1, "correction": "ttc",
                                                    **liteca}}}
    if sol == "exact":
        wf["7"] = {"class_type": "SolH3Exact", "inputs": {"model": ["6", 0]}}
    elif sol == "sol":
        wf["7"] = {"class_type": "SolH3Experimental",
                   "inputs": {"model": ["6", 0], "exact_fusion": True, "tau": 1.0,
                              "dense_evaluations": 1, "dense_layers": 2}}

    if mode == "r2v":
        cond = {"clip": ["13", 0], "vae": ["11", 0], "audio_vae": ["24", 0],
                "prompt": prompt, "width": width, "height": height,
                "length": length, "ref_image_size": ref_image_size}
        # Autogrow slots are addressed by their dotted, prefixed ids -- the same
        # names the UI graph uses. Only connected slots are sent.
        for i, name in enumerate(ref_images):
            wf["21%d" % i] = {"class_type": "LoadImage",
                              "inputs": {"image": name}}
            cond["ref_images.ref_image_%d" % i] = ["21%d" % i, 0]
        for i, name in enumerate(ref_videos):
            load, split = "22%d" % i, "225%d" % i
            wf[load] = {"class_type": "LoadVideo", "inputs": {"file": name}}
            wf[split] = {"class_type": "GetVideoComponents",
                         "inputs": {"video": [load, 0]}}
            cond["ref_videos.ref_video_%d" % i] = [split, 0]
            if ref_video_audio:
                # slot 1 of GetVideoComponents is the source's own soundtrack
                cond["ref_video_audios.ref_video_audio_%d" % i] = [split, 1]
        for i, name in enumerate(ref_audios):
            wf["230%d" % i] = {"class_type": "LoadAudio", "inputs": {"audio": name}}
            cond["ref_audios.ref_audio_%d" % i] = ["230%d" % i, 0]
        wf["104"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": cond}
    else:
        # first_frame / last_frame are optional; leaving both unconnected is t2v.
        cond = {"clip": ["13", 0], "vae": ["11", 0], "prompt": prompt,
                "width": width, "height": height, "length": length}
        if first_frame:
            wf["200"] = {"class_type": "LoadImage", "inputs": {"image": first_frame}}
            cond["first_frame"] = ["200", 0]
        if last_frame:
            wf["201"] = {"class_type": "LoadImage", "inputs": {"image": last_frame}}
            cond["last_frame"] = ["201", 0]
        wf["104"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": cond}

    return wf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--mode", choices=["t2v", "i2v", "r2v"], default=None,
                   help="default: inferred from the reference flags")
    p.add_argument("--width", type=int, default=864)
    p.add_argument("--height", type=int, default=480)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--length", type=int, default=None, help="frame count, must be 17k+5")
    g.add_argument("--seconds", type=float, default=None)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--sampler", default="res_multistep")
    p.add_argument("--scheduler", default="simple")
    p.add_argument("--prefix", default="video/MiniMax_H3")
    p.add_argument("--unet", default=None, help="override the checkpoint")
    p.add_argument("--sol", choices=["off", "exact", "sol"], default="off",
                   help="ComfyUI-Sol-H3 patch: exact runtime, or exact + Sol-Attn")
    # i2v
    p.add_argument("--first-frame", default=None,
                   help="i2v: filename in ComfyUI/input (run.sh uploads local paths)")
    p.add_argument("--last-frame", default=None)
    # r2v
    p.add_argument("--ref-image", action="append", default=[],
                   help="r2v: repeatable, up to 9; becomes <Picture i> in prompt order")
    p.add_argument("--ref-video", action="append", default=[],
                   help="r2v: repeatable, up to 3; becomes <Video k>")
    p.add_argument("--ref-audio", action="append", default=[],
                   help="r2v: repeatable, up to 3; becomes <Audio j>")
    p.add_argument("--ref-video-audio", action="store_true",
                   help="r2v: also feed each --ref-video's own soundtrack as its <Audio j>")
    p.add_argument("--ref-image-size", choices=["match", "max"], default="match")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()

    mode = a.mode
    if mode is None:
        if a.ref_image or a.ref_video or a.ref_audio:
            mode = "r2v"
        elif a.first_frame or a.last_frame:
            mode = "i2v"
        else:
            mode = "t2v"

    if mode == "i2v" and not (a.first_frame or a.last_frame):
        sys.exit("--mode i2v needs --first-frame (and/or --last-frame)")
    if mode != "r2v" and (a.ref_image or a.ref_video or a.ref_audio):
        sys.exit("reference inputs only exist in --mode r2v")
    if mode == "r2v" and (a.first_frame or a.last_frame):
        sys.exit("r2v has no keyframe inputs; use --ref-image or --mode i2v")
    if len(a.ref_image) > MAX_REF_IMAGES:
        sys.exit("at most %d reference images" % MAX_REF_IMAGES)
    if len(a.ref_video) > MAX_REF_VIDEOS:
        sys.exit("at most %d reference videos" % MAX_REF_VIDEOS)
    if len(a.ref_audio) > MAX_REF_AUDIOS:
        sys.exit("at most %d reference audios" % MAX_REF_AUDIOS)

    if a.seconds is not None:
        length = snap_length(a.seconds)
    elif a.length is not None:
        length = a.length
    else:
        length = 124
    if length % 17 != 5 % 17:
        sys.exit(f"length {length} is not on the 17k+5 grid (try {snap_length(length/FPS)})")

    wf = build(a.prompt, a.seed, a.width, a.height, length, a.steps,
               a.sampler, a.scheduler, filename_prefix=a.prefix, mode=mode,
               first_frame=a.first_frame, last_frame=a.last_frame,
               ref_images=a.ref_image, ref_videos=a.ref_video,
               ref_audios=a.ref_audio, ref_video_audio=a.ref_video_audio,
               ref_image_size=a.ref_image_size, unet=a.unet, sol=a.sol)
    js = json.dumps(wf, indent=2)
    if a.out == "-":
        print(js)
    else:
        open(a.out, "w").write(js)


if __name__ == "__main__":
    main()
