#!/usr/bin/env python3
"""Build an API-format prompt for LongCat-Video-Avatar 1.6 (audio-driven talking video).

Native nodes from Comfy-Org/ComfyUI PR #17831 (LongCatAvatarToVideo, LongCatCache,
GetAudioDuration) -- not in a release yet; see longcat_avatar.md for how the
:8189 container was patched.

Recipe = the PR's reference workflow, with its StartLoop/EndLoop unrolled into
a flat chain of segments so the graph is plain API JSON:

  UNETLoader longcat-avatar-1.6_int8_convrot
    +-> LoRA dmd  (1.0) -> steps 0..4 of 8 (add noise)   } SamplerCustom x2,
    +-> LoRA opsd (1.0) -> steps 4..8 of 8 (no noise)    } euler, simple, cfg 1
  umT5-XXL (wan) prompt / negative, Wan 2.1 VAE, Whisper large-v3 audio encoder

  segment k:  LongCatAvatarToVideo(start_image = identity reference,
                                   previous_frames = decoded segment k-1,
                                   video_frame_offset = k * (length - overlap))
              -> 2-stage sampling -> VAEDecode -> drop the first trim_image frames
  all segments -> ImageBatch -> CreateVideo(25 fps, + the speech) -> SaveVideo

Total frames = length + (segments - 1) * (length - overlap). The speech file
should be at least that long / 25 s; it is attached to the video as is.
"""
import argparse
import json
import math

NEG = ("Close-up, Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
       "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
       "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused "
       "fingers, still picture, messy background, three legs, many people in the background, walking backwards")


def frames_for(segments, length=93, overlap=13):
    return length + (segments - 1) * (length - overlap)


def segments_for(seconds, length=93, overlap=13, fps=25):
    return max(1, math.ceil((seconds * fps - length) / (length - overlap)) + 1)


def build(image, audio, prompt, width=576, height=768, segments=1, length=93, overlap=13, seed=1,
          steps=8, split=4, audio_strength=1.0, ref_frame_index=10, cache=None,
          prefix="longcat/avatar", unet="longcat-avatar-1.6_int8_convrot.safetensors",
          te="umt5_xxl_int8_convrot.safetensors"):
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["1", 0], "strength_model": 1.0,
                         "lora_name": "longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors"}},
        "3": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["1", 0], "strength_model": 1.0,
                         "lora_name": "longcat-avatar-1.6_opsd_lora_rank128_bf16.safetensors"}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": te, "type": "wan", "device": "default"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 0], "text": NEG}},
        "7": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "8": {"class_type": "AudioEncoderLoader",
              "inputs": {"audio_encoder_name": "whisper_large_v3_encoder_fp16.safetensors"}},
        "9": {"class_type": "LoadAudio", "inputs": {"audio": audio}},
        "10": {"class_type": "LoadImage", "inputs": {"image": image}},
        "11": {"class_type": "AudioEncoderEncode", "inputs": {"audio_encoder": ["8", 0], "audio": ["9", 0]}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
    }
    m_hi, m_lo = ["2", 0], ["3", 0]
    if cache:  # LongCatCache wraps each model: where the condition-frame cache lives
        wf["13"] = {"class_type": "LongCatCache", "inputs": {"model": ["2", 0], "device": cache, "dtype": "default"}}
        wf["14"] = {"class_type": "LongCatCache", "inputs": {"model": ["3", 0], "device": cache, "dtype": "default"}}
        m_hi, m_lo = ["13", 0], ["14", 0]
    wf["15"] = {"class_type": "BasicScheduler",
                "inputs": {"model": m_hi, "scheduler": "simple", "steps": steps, "denoise": 1.0}}
    wf["16"] = {"class_type": "SplitSigmas", "inputs": {"sigmas": ["15", 0], "step": split}}

    batch = None
    for k in range(segments):
        b = 100 + 10 * k
        lc = {"positive": ["5", 0], "negative": ["6", 0], "vae": ["7", 0], "width": width, "height": height,
              "length": length, "audio_encoder_output_1": ["11", 0], "mode": "single_speaker",
              "video_frame_offset": k * (length - overlap), "overlap_frames": overlap,
              "ref_frame_index": ref_frame_index, "ref_mask_frame_range": 0,
              "audio_strength": audio_strength, "start_image": ["10", 0]}
        if k:
            lc["previous_frames"] = [str(b - 10 + 3), 0]
        wf[str(b)] = {"class_type": "LongCatAvatarToVideo", "inputs": lc}
        wf[str(b + 1)] = {"class_type": "SamplerCustom",
                          "inputs": {"model": m_hi, "add_noise": True, "noise_seed": seed + k, "cfg": 1.0,
                                     "positive": [str(b), 0], "negative": [str(b), 1], "sampler": ["12", 0],
                                     "sigmas": ["16", 0], "latent_image": [str(b), 2]}}
        wf[str(b + 2)] = {"class_type": "SamplerCustom",
                          "inputs": {"model": m_lo, "add_noise": False, "noise_seed": seed + k, "cfg": 1.0,
                                     "positive": [str(b), 0], "negative": [str(b), 1], "sampler": ["12", 0],
                                     "sigmas": ["16", 1], "latent_image": [str(b + 1), 0]}}
        wf[str(b + 3)] = {"class_type": "VAEDecode", "inputs": {"samples": [str(b + 2), 0], "vae": ["7", 0]}}
        wf[str(b + 4)] = {"class_type": "ImageFromBatch",
                          "inputs": {"image": [str(b + 3), 0], "batch_index": [str(b), 3], "length": 4096}}
        if batch is None:
            batch = [str(b + 4), 0]
        else:
            wf[str(b + 5)] = {"class_type": "ImageBatch", "inputs": {"image1": batch, "image2": [str(b + 4), 0]}}
            batch = [str(b + 5), 0]
    wf["90"] = {"class_type": "CreateVideo", "inputs": {"images": batch, "audio": ["9", 0], "fps": 25.0}}
    wf["91"] = {"class_type": "SaveVideo",
                "inputs": {"video": ["90", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}}
    return wf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="filename in ComfyUI/input")
    p.add_argument("--audio", required=True, help="filename in ComfyUI/input")
    p.add_argument("--prompt", required=True)
    p.add_argument("--width", type=int, default=576)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--segments", type=int, default=1, help="93-frame segments (13-frame overlap)")
    p.add_argument("--seconds", type=float, help="derive --segments from a speech length")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--audio-strength", type=float, default=1.0)
    p.add_argument("--cache", choices=["auto", "gpu", "cpu", "off"])
    p.add_argument("--prefix", default="longcat/avatar")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()
    seg = segments_for(a.seconds) if a.seconds else a.segments
    wf = build(a.image, a.audio, a.prompt, a.width, a.height, seg, seed=a.seed,
               audio_strength=a.audio_strength, cache=a.cache, prefix=a.prefix)
    js = json.dumps(wf, indent=2)
    print(js) if a.out == "-" else open(a.out, "w").write(js + "\n")


if __name__ == "__main__":
    main()
