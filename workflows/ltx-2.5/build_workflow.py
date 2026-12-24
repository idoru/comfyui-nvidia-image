#!/usr/bin/env python3
"""Build API-format ComfyUI prompts for the LTX-2.5 T2V/I2V distilled workflows.

Hand-flattens the shipped UI templates
  ComfyUI-LTXVideo/example_workflows/2.5/LTX-2.5_T2V_I2V_{Single,Two}_Stage_Distilled.json
(which are subgraph-based UI format that POST /prompt cannot accept) into the flat
{node_id: {class_type, inputs}} dict the API requires.

Values were resolved from the PARENT subgraph-instance widgets_values, not from the
inner nodes' widgets_values -- the inner ones are stale dead placeholders.
"""
import argparse
import json
import sys

# ---- models (resolved from the parent 'Load Models' instance node) ----
UNET = "ltx-2.5-22b-distilled-transformer-bf16.safetensors"
VIDEO_VAE = "ltx-2.5-video-vae-bf16.safetensors"
AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
TEXT_ENCODER = "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"   # gemma4-12b w/ proj
TEXT_ENHANCER = "gemma4_e2b_it_bf16.safetensors"                 # gemma4 e2b it
UPSCALER = "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"

# ---- distilled sigma schedules, verbatim from the templates' ManualSigmas ----
SIGMAS_STAGE1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"  # 8 steps
SIGMAS_STAGE2 = "0.85, 0.7250, 0.4219, 0.0"                                             # 3 steps


def snap_length(seconds, fps):
    """Template's ComfyMathExpression 'calculate frames count': 1 + floor(a*b/8)*8.

    LTX-2.5 requires frame count == 1 + 8k (EmptyLTXVLatentVideo declares step=8).
    """
    return 1 + (int(fps * seconds) // 8) * 8


def build(prompt, seed, two_stage=False, negative="", width=960, height=544,
          length=121, fps=24.0, cfg=1.0, sampler="euler_ancestral",
          sigmas=SIGMAS_STAGE1, image=None, img_strength=0.7, img_compression=18,
          seed2=None, cfg2=1.0, sampler2="euler", sigmas2=SIGMAS_STAGE2,
          img_strength2=1.0, enhance=False, enhancer_seed=457289196,
          tile=(512, 64, 128, 32), bit_depth=8, filename_prefix="video/LTX25",
          weight_dtype="default"):
    """Return the flat API graph. `image` = filename in ComfyUI/input (None => t2v)."""
    if seed2 is None:
        seed2 = seed
    i2v = image is not None
    g = {}

    # ---------------- Load Models ----------------
    g["1"] = {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}}
    g["2"] = {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}}
    g["3"] = {"class_type": "UNETLoader",
              "inputs": {"unet_name": UNET, "weight_dtype": weight_dtype}}
    g["4"] = {"class_type": "CLIPLoader",
              "inputs": {"clip_name": TEXT_ENCODER, "type": "ltxv", "device": "default"}}

    # ---------------- Input Parameters / text ----------------
    pos_src = prompt
    if enhance:
        # gemma4-e2b local prompt rewriter (TextGenerateLTX2Prompt), off by default
        g["5"] = {"class_type": "CLIPLoader",
                  "inputs": {"clip_name": TEXT_ENHANCER, "type": "ltxv", "device": "default"}}
        enh = {"clip": ["5", 0], "prompt": prompt, "max_length": 600,
               "sampling_mode": "on", "sampling_mode.temperature": 0.01,
               "sampling_mode.top_k": 0, "sampling_mode.top_p": 1.0,
               "sampling_mode.min_p": 0.0, "sampling_mode.repetition_penalty": 1.15,
               "sampling_mode.presence_penalty": 0.0, "sampling_mode.seed": enhancer_seed,
               "thinking": False, "use_default_template": True}
        if i2v:
            enh["image"] = ["31", 0]
        g["6"] = {"class_type": "TextGenerateLTX2Prompt", "inputs": enh}
        pos_src = ["6", 0]

    g["10"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": pos_src}}
    g["11"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": negative}}
    g["12"] = {"class_type": "LTXVConditioning",
               "inputs": {"positive": ["10", 0], "negative": ["11", 0], "frame_rate": fps}}

    # ---------------- Preprocess ----------------
    g["20"] = {"class_type": "EmptyLTXVLatentVideo",
               "inputs": {"width": width, "height": height, "length": length, "batch_size": 1}}
    g["22"] = {"class_type": "LTXVEmptyLatentAudio",
               "inputs": {"frames_number": length, "frame_rate": int(fps),
                          "batch_size": 1, "audio_vae": ["2", 0]}}

    video_latent = ["20", 0]
    if i2v:
        g["30"] = {"class_type": "LoadImage", "inputs": {"image": image}}
        # ResizeImageMaskNode: COMFY_DYNAMICCOMBO_V3 -> option key + dotted sub-input.
        g["31"] = {"class_type": "ResizeImageMaskNode",
                   "inputs": {"input": ["30", 0],
                              "resize_type": "scale longer dimension",
                              "resize_type.longer_size": 1536,
                              "scale_method": "lanczos"}}
        g["32"] = {"class_type": "LTXVPreprocess",
                   "inputs": {"image": ["31", 0], "img_compression": img_compression}}
        # bypass=false: encode the still into the leading latent frames.
        g["33"] = {"class_type": "LTXVImgToVideoInplace",
                   "inputs": {"vae": ["1", 0], "image": ["32", 0], "latent": ["20", 0],
                              "strength": img_strength, "bypass": False}}
        video_latent = ["33", 0]
    # (t2v: the template sets bypass=true, and LTXVImgToVideoInplace then returns its
    #  `latent` input untouched -- so dropping the whole image chain is exactly equivalent.)

    g["23"] = {"class_type": "LTXVConcatAVLatent",
               "inputs": {"video_latent": video_latent, "audio_latent": ["22", 0]}}

    # ---------------- Stage 1 sampler (8 distilled steps) ----------------
    g["40"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
    g["41"] = {"class_type": "CFGGuider",
               "inputs": {"model": ["3", 0], "positive": ["12", 0],
                          "negative": ["12", 1], "cfg": cfg}}
    g["42"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler}}
    g["43"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": sigmas}}
    g["44"] = {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["40", 0], "guider": ["41", 0], "sampler": ["42", 0],
                          "sigmas": ["43", 0], "latent_image": ["23", 0]}}
    g["45"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["44", 0]}}

    dec_video, dec_audio = ["45", 0], ["45", 1]

    # ---------------- Stage 2: x2 latent upscale + 3 more steps ----------------
    if two_stage:
        g["7"] = {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": UPSCALER}}
        g["60"] = {"class_type": "LTXVLatentUpsampler",
                   "inputs": {"samples": ["45", 0], "upscale_model": ["7", 0], "vae": ["1", 0]}}
        up = ["60", 0]
        if i2v:
            g["61"] = {"class_type": "LTXVImgToVideoInplace",
                       "inputs": {"vae": ["1", 0], "image": ["31", 0], "latent": ["60", 0],
                                  "strength": img_strength2, "bypass": False}}
            up = ["61", 0]
        g["62"] = {"class_type": "LTXVConcatAVLatent",
                   "inputs": {"video_latent": up, "audio_latent": ["45", 1]}}
        g["63"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed2}}
        g["64"] = {"class_type": "CFGGuider",
                   "inputs": {"model": ["3", 0], "positive": ["12", 0],
                              "negative": ["12", 1], "cfg": cfg2}}
        g["65"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler2}}
        g["66"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": sigmas2}}
        g["67"] = {"class_type": "SamplerCustomAdvanced",
                   "inputs": {"noise": ["63", 0], "guider": ["64", 0], "sampler": ["65", 0],
                              "sigmas": ["66", 0], "latent_image": ["62", 0]}}
        g["68"] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["67", 0]}}
        dec_video, dec_audio = ["68", 0], ["68", 1]

    # ---------------- Decode ----------------
    ts, ov, tsz, tov = tile
    g["50"] = {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": dec_video, "vae": ["1", 0], "tile_size": ts,
                          "overlap": ov, "temporal_size": tsz, "temporal_overlap": tov}}
    g["51"] = {"class_type": "LTXVAudioVAEDecode",
               "inputs": {"samples": dec_audio, "audio_vae": ["2", 0]}}
    g["52"] = {"class_type": "CreateVideo",
               "inputs": {"images": ["50", 0], "audio": ["51", 0],
                          "fps": fps, "bit_depth": bit_depth}}
    g["53"] = {"class_type": "SaveVideo",
               "inputs": {"video": ["52", 0], "filename_prefix": filename_prefix,
                          "format": "auto", "codec": "auto"}}
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default="")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--seed2", type=int, default=None, help="stage-2 noise seed (default: --seed)")
    p.add_argument("--two-stage", action="store_true")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=544)
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--length", type=int, default=None, help="frame count; must be 1+8k")
    grp.add_argument("--seconds", type=float, default=None)
    p.add_argument("--fps", type=float, default=24.0)
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--cfg2", type=float, default=1.0)
    p.add_argument("--sampler", default="euler_ancestral")
    p.add_argument("--sampler2", default="euler")
    p.add_argument("--sigmas", default=SIGMAS_STAGE1)
    p.add_argument("--sigmas2", default=SIGMAS_STAGE2)
    p.add_argument("--image", default=None, help="filename inside ComfyUI/input => i2v")
    p.add_argument("--img-strength", type=float, default=0.7)
    p.add_argument("--img-strength2", type=float, default=1.0)
    p.add_argument("--img-compression", type=int, default=18)
    p.add_argument("--enhance", action="store_true", help="local gemma4-e2b prompt rewriter")
    p.add_argument("--enhancer-seed", type=int, default=457289196)
    p.add_argument("--tile", default="512,64,128,32", help="tile_size,overlap,temporal_size,temporal_overlap")
    p.add_argument("--weight-dtype", default="default")
    p.add_argument("--prefix", default="video/LTX25")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()

    if a.seconds is not None:
        length = snap_length(a.seconds, a.fps)
    elif a.length is not None:
        length = a.length
    else:
        length = 121
    if length % 8 != 1:
        sys.exit("length %d is not on the 1+8k grid (nearest valid: %d)"
                 % (length, 1 + ((length - 1) // 8) * 8))
    for n, v in (("width", a.width), ("height", a.height)):
        if v % 32:
            sys.exit("%s %d must be a multiple of 32" % (n, v))

    tile = tuple(int(x) for x in a.tile.split(","))
    wf = build(a.prompt, a.seed, two_stage=a.two_stage, negative=a.negative,
               width=a.width, height=a.height, length=length, fps=a.fps,
               cfg=a.cfg, sampler=a.sampler, sigmas=a.sigmas,
               image=a.image, img_strength=a.img_strength,
               img_compression=a.img_compression, seed2=a.seed2, cfg2=a.cfg2,
               sampler2=a.sampler2, sigmas2=a.sigmas2, img_strength2=a.img_strength2,
               enhance=a.enhance, enhancer_seed=a.enhancer_seed, tile=tile,
               filename_prefix=a.prefix, weight_dtype=a.weight_dtype)
    js = json.dumps(wf, indent=2)
    if a.out == "-":
        print(js)
    else:
        open(a.out, "w").write(js)
        sys.stderr.write("length=%d (%.3fs @ %g fps) -> %s\n"
                         % (length, length / a.fps, a.fps, a.out))


if __name__ == "__main__":
    main()
