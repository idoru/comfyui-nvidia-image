#!/usr/bin/env python3
"""Build API-format ComfyUI prompts for Open-H3-Regenerate-2K: a 1344x768 H3 draft
regenerated at 2560x1440 in three refine steps.

NVlabs' Open-H3-Regenerate-2K (Efficient-Large-Model/Open-H3-Regenerate-2K) is
one merged LoRA (Open-H3 refiner + LightX2V Turbo + LMS Sharp) on the MiniMax-H3
transformer plus a 3D-conv latent upscaler. ComfyUI runs it natively
with DrakenZA's repack of the LoRA (Sharp's AdaLN curve branches are not in it):

  draft  : any H3 graph at 1344x768 -> SaveMiniMaxH3AVLatentCache   (stage "draft")
  refine : LoadMiniMaxH3AVLatentCache -> MiniMaxH3LatentUpscaleWithModel 2560x1440
           -> UNETLoader + LoraLoaderModelOnly (the LoRA only touches attention and MLP
              weights, so it applies to Comfy-Org's pruned checkpoints too; on the fox
              clip pruned int8 and the original bf16 agree to 41 dB)
           -> ManualSigmas 0.909375, 0.857143, 0.666667, 0 -> euler, CFG 1 (BasicGuider)
           -> VAEDecode; audio is the draft's, decoded from the cached latent

The reference refines with fixed silence on the audio stream and writes video
only; here the audio stream rides along through the sampler and the draft's own
decoded audio is muxed in, so the 2K clip keeps the draft's sound.
"""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WF = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(WF, "minimax-h3"))
import build_workflow as h3  # noqa: E402

_spec = importlib.util.spec_from_file_location("pih3", os.path.join(WF, "pi-h3", "build_workflow.py"))
pih3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pih3)

LORAS = {"full": "open_h3_regenerate_2k_comfy_swiglu_fixed.safetensors",
         "r128": "minimax_h3_open_regenerate_2k_r128_comfyui_bf16_swiglu_fixed.safetensors",
         # Rkss's independent conversion of the same merged LoRA: r576 is exact, r64 is an
         # adaptive-rank SVD (>= 64 per linear, ~2% relative error target)
         "rkss_r576": "minimax_h3_open_regenerate_2k_rank576_comfyui_bf16.safetensors",
         "rkss_r64": "minimax_h3_open_regenerate_2k_rank64_comfyui_bf16.safetensors"}
# Open-H3-Regenerate-2K-IC: in-context LoRA on the Ref2VA transformer, loaded after
# HyperFlow 8-step and LMS Sharp (slmonker's ComfyUI conversion + companion nodes)
IC_BASE = "minimax_h3_ref2va_int8_convrot.safetensors"
IC_LORAS = ["minimax_h3_hyperflow_8step_v1.0_comfyui_bf16.safetensors",
            "minimax_h3_lms_v1.0_r64.safetensors",
            "minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors"]
BASES = {"bf16": "minimax_h3_fl2va_bf16.safetensors",                    # original release
         "pruned_int8": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",   # ratified default
         "pruned_bf16": "minimax_h3_fl2va_pruned_bf16.safetensors",
         "int8": "minimax_h3_fl2va_int8_convrot.safetensors"}
UPSCALER = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
SIGMAS = {3: "0.909375, 0.857143, 0.666667, 0", 2: "0.7, 0.494118, 0"}
# container-side; output/ is bind-mounted, so caches persist and are visible on the host
CACHE_DIR = "/home/ubuntu/ComfyUI/output/newmodels/regen2k/latents"


def cache_path(name):
    return "%s/%s.safetensors" % (CACHE_DIR, name)


def build_draft(prompt, seed, name, source="h3", length=124, filename_prefix=None,
                first_frame=None, last_frame=None):
    """1344x768 draft that also caches its AV latent. source: h3 (pruned int8, 20 steps) or pi2 / pi4."""
    prefix = filename_prefix or "newmodels/regen2k/draft/%s" % name
    if source == "h3":
        wf = h3.build(prompt, seed, width=1344, height=768, length=length, filename_prefix=prefix,
                      mode="i2v" if (first_frame or last_frame) else "t2v",
                      first_frame=first_frame, last_frame=last_frame)
    elif source in ("pi2", "pi4"):
        wf = pih3.build(prompt, seed, width=1344, height=768, length=length, steps=int(source[2]),
                        filename_prefix=prefix, first_frame=first_frame, last_frame=last_frame)
    else:
        raise ValueError("source must be h3, pi2 or pi4")
    wf["60"] = {"class_type": "SaveMiniMaxH3AVLatentCache",
                "inputs": {"samples": ["14", 0], "cache_path": cache_path(name)}}
    return wf


def build_refine(prompt, seed, name, base="pruned_int8", lora="full", lora_strength=1.0, steps=3,
                 attn="dense", width=2560, height=1440, length=124, filename_prefix=None):
    """attn: dense; native (core BlockSparseAttention spark-attn, ComfyUI >= 0.48.0); or the retired
    Spark-H3 node's "speed" (every step sparse) / "fidelity" (first ~20% of calls dense,
    like the reference sol_engine forward keeping refine step 0 dense)."""
    prefix = filename_prefix or "newmodels/regen2k/refine/%s" % name
    wf = {
        "6": {"class_type": "UNETLoader", "inputs": {"unet_name": BASES[base], "weight_dtype": "default"}},
        "40": {"class_type": "LoraLoaderModelOnly",
               "inputs": {"model": ["6", 0], "lora_name": LORAS[lora], "strength_model": lora_strength}},
        "13": {"class_type": "CLIPLoader",
               "inputs": {"clip_name": h3.CLIP, "type": "minimax", "device": "default"}},
        "11": {"class_type": "VAELoader", "inputs": {"vae_name": h3.VIDEO_VAE}},
        "24": {"class_type": "VAELoader", "inputs": {"vae_name": h3.AUDIO_VAE}},
        "50": {"class_type": "LoadMiniMaxH3AVLatentCache", "inputs": {"cache_path": cache_path(name)}},
        "51": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": UPSCALER}},
        "52": {"class_type": "MiniMaxH3LatentUpscaleWithModel",
               "inputs": {"model": ["51", 0], "samples": ["50", 0], "width": width, "height": height}},
        "104": {"class_type": "MiniMaxH3ImageToVideo",
                "inputs": {"clip": ["13", 0], "vae": ["11", 0], "prompt": prompt,
                           "width": width, "height": height, "length": length}},
        "15": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "17": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {"class_type": "ManualSigmas", "inputs": {"sigmas": SIGMAS[steps]}},
        "16": {"class_type": "BasicGuider", "inputs": {"model": ["40", 0], "conditioning": ["104", 0]}},
        "14": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["15", 0], "guider": ["16", 0], "sampler": ["17", 0],
                          "sigmas": ["9", 0], "latent_image": ["52", 0]}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["11", 0]}},
        "23": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["50", 0], "vae": ["24", 0]}},
        "91": {"class_type": "CreateVideo",
               "inputs": {"images": ["10", 0], "audio": ["23", 0], "fps": h3.FPS, "bit_depth": 8}},
        "92": {"class_type": "SaveVideo",
               "inputs": {"video": ["91", 0], "filename_prefix": prefix, "format": "auto", "codec": "auto"}},
    }
    if attn == "native":
        wf["41"] = native_spark(["40", 0])
        wf["16"]["inputs"]["model"] = ["41", 0]
    elif attn != "dense":
        if attn not in ("speed", "fidelity"):
            raise ValueError("attn must be dense, speed, fidelity or native")
        spark = dict(pih3.SPARK, model=["40", 0], steps=steps, mode=attn,
                     warmup_ratio=0.0 if attn == "speed" else 0.2)
        wf["41"] = {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": spark}
        wf["16"]["inputs"]["model"] = ["41", 0]
    return wf


def native_spark(model, keep_percent=20.0):
    """Core BlockSparseAttention in spark-attn mode (ComfyUI 0.48.0, #17988), set up like the Spark-H3
    node's 'speed' preset: 20 % of key blocks kept exactly, every step sparse, conditioning rows and
    sequences under 12288 tokens dense."""
    return {"class_type": "BlockSparseAttention",
            "inputs": {"model": model, "selection": "spark-attn", "selection.keep_percent": keep_percent,
                       "start_percent": 0.0, "end_percent": 1.0, "dense_blocks": "", "min_tokens": 12288,
                       "extra_tokens": 256, "sink_conditioning": "exact_kv_and_rows", "verbose": False}}


def build_ic(draft_video, caption, seed, sampler="up3", attn="dense", width=2560, height=1440,
             base=IC_BASE, filename_prefix="newmodels/regen2k/ic/clip"):
    """Open-H3-Regenerate-2K-IC on a 1344x768 draft MP4 (an input/ filename).

    The draft rides in Ref2VA's context as <Video 1>; the target is the draft's latent
    upscaled to 2560x1440 with the official silence latent pinned on the audio rows
    (ComfyUI-OpenH3Regenerate2KIC). sampler: up3 / up4 (noise the upscaled latent to
    sigma 0.835 / 0.923) or hf8 (from noise). The draft's audio is muxed back in.
    The reference decodes with NVlabs' fast VAE; this uses the standard H3 VAE, as
    the LoRA refine does.
    """
    wf = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": draft_video}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "OpenH3ICDraft",
              "inputs": {"images": ["2", 0], "audio": ["2", 1], "source_fps": ["2", 2],
                         "target_width": 1344, "target_height": 768, "frame_count": 124,
                         "output_fps": 24, "fit": "cover", "audio_mode": "trim_pad"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": h3.VIDEO_VAE}},
        "6": {"class_type": "CLIPLoader", "inputs": {"clip_name": h3.CLIP, "type": "minimax", "device": "default"}},
        "7": {"class_type": "UNETLoader", "inputs": {"unet_name": base, "weight_dtype": "default"}},
    }
    prev = ["7", 0]
    for i, name in enumerate(IC_LORAS):
        nid = str(8 + i)
        wf[nid] = {"class_type": "LoraLoaderModelOnly",
                   "inputs": {"model": prev, "lora_name": name, "strength_model": 1.0}}
        prev = [nid, 0]
    wf.update({
        "11": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": prev, "shift_video": 12.0, "shift_audio": 3.0}},
        "12": {"class_type": "OpenH3ICPrompt", "inputs": {"caption": caption}},
        "13": {"class_type": "MiniMaxH3ReferenceToVideo",
               "inputs": {"clip": ["6", 0], "vae": ["4", 0], "prompt": ["12", 0], "width": width, "height": height,
                          "length": 124, "ref_image_size": "match", "ref_videos.ref_video_0": ["3", 0]}},
        "14": {"class_type": "VAEEncode", "inputs": {"pixels": ["3", 0], "vae": ["4", 0]}},
        "15": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": UPSCALER}},
        "16": {"class_type": "MiniMaxH3LatentUpscaleWithModel",
               "inputs": {"model": ["15", 0], "samples": ["14", 0], "width": width, "height": height}},
        "17": {"class_type": "OpenH3ICComposeLatent",
               "inputs": {"video_latent": ["16", 0], "reference_latent": ["13", 1], "pin_audio": True}},
        "18": {"class_type": "OpenH3ICSigmas", "inputs": {"sampler": sampler, "custom_sigmas": ""}},
        "19": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "20": {"class_type": "BasicGuider", "inputs": {"model": ["11", 0], "conditioning": ["13", 0]}},
        "21": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "22": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["19", 0], "guider": ["20", 0], "sampler": ["21", 0], "sigmas": ["18", 0],
                          "latent_image": ["17", 0]}},
        "23": {"class_type": "VAEDecode", "inputs": {"samples": ["22", 0], "vae": ["4", 0]}},
        "24": {"class_type": "CreateVideo", "inputs": {"images": ["23", 0], "audio": ["3", 1], "fps": 24, "bit_depth": 8}},
        "25": {"class_type": "SaveVideo",
               "inputs": {"video": ["24", 0], "filename_prefix": filename_prefix, "format": "auto", "codec": "auto"}},
    })
    if attn != "dense":
        steps = {"up3": 3, "up4": 4, "hf8": 8}[sampler]
        spark = dict(pih3.SPARK, model=["11", 0], steps=steps, mode=attn,
                     warmup_ratio=0.0 if attn == "speed" else 0.2)
        wf["30"] = {"class_type": "MiniMaxH3SparkAttentionSM120", "inputs": spark}
        wf["20"]["inputs"]["model"] = ["30", 0]
    return wf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["draft", "refine"])
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--name", required=True, help="latent cache name shared by the two stages")
    p.add_argument("--source", choices=["h3", "pi2", "pi4"], default="h3", help="draft model")
    p.add_argument("--base", choices=list(BASES), default="pruned_int8", help="refine: H3 checkpoint")
    p.add_argument("--attn", choices=["dense", "native", "speed", "fidelity"], default="native",
                   help="refine: native = core spark-attn (ComfyUI >= 0.48.0); speed / fidelity = the retired Spark-H3 node")
    p.add_argument("--lora", choices=list(LORAS), default="full")
    p.add_argument("--steps", type=int, choices=[2, 3], default=3)
    p.add_argument("--first-frame", default=None)
    p.add_argument("--last-frame", default=None)
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()
    if a.stage == "draft":
        wf = build_draft(a.prompt, a.seed, a.name, a.source, first_frame=a.first_frame, last_frame=a.last_frame)
    else:
        wf = build_refine(a.prompt, a.seed, a.name, a.base, a.lora, steps=a.steps, attn=a.attn)
    js = json.dumps(wf, indent=2)
    if a.out == "-":
        print(js)
    else:
        open(a.out, "w").write(js + "\n")


if __name__ == "__main__":
    main()
