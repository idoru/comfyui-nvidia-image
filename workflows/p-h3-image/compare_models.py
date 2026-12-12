#!/usr/bin/env python3
"""API-format text-to-image graphs for the models P-H3-Image is benchmarked against.

Each preset is the model's reference recipe, all at int8_convrot weights so the
comparison is like-for-like on precision:

  klein   FLUX.3 Image Klein -- the settings of the klein3 precision study
          (ModelSamplingFlux 2.77259, euler/simple, 16 steps, cfg 1).
  zimage  Z-Image Turbo      -- the image_z_image_turbo template
          (AuraFlow shift 3, res_multistep/simple, 8 steps, cfg 1).
  krea2   Krea-2 Turbo       -- the image_krea2_turbo_t2i_int8 template
          (euler/simple, 8 steps, cfg 1, no LoRA, no prompt rewrite).

P-H3-Image itself is built by build_workflow.py next to this file.
"""

PRESETS = {
    "klein": {"unet": "flux3-image-klein-int8-convrot.safetensors",
              "clip": ("qwen3vl_4b_int8_convrot.safetensors", "flux3"),
              "vae": "flux2-vae.safetensors", "steps": 16,
              "sampler": "euler", "scheduler": "simple", "latent": "EmptyFlux2LatentImage"},
    "zimage": {"unet": "z_image_turbo_int8_convrot.safetensors",
               "clip": ("qwen_3_4b.safetensors", "lumina2"),
               "vae": "ae.safetensors", "steps": 8,
               "sampler": "res_multistep", "scheduler": "simple", "latent": "EmptySD3LatentImage"},
    "krea2": {"unet": "krea2_turbo_int8_convrot.safetensors",
              "clip": ("qwen3vl_4b_int8_convrot.safetensors", "krea2"),
              "vae": "qwen_image_vae.safetensors", "steps": 8,
              "sampler": "euler", "scheduler": "simple", "latent": "EmptyLatentImage"},
}


def build(model, prompt, seed, width, height, filename_prefix):
    p = PRESETS[model]
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": p["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": p["clip"][0], "type": p["clip"][1], "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": p["vae"]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "7": {"class_type": p["latent"], "inputs": {"width": width, "height": height, "batch_size": 1}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": filename_prefix}},
    }
    model_ref = ["1", 0]
    if model == "klein":
        wf["4"] = {"class_type": "ModelSamplingFlux",
                   "inputs": {"model": ["1", 0], "max_shift": 2.77259, "base_shift": 2.77259,
                              "width": width, "height": height}}
        wf["6"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}}
        model_ref = ["4", 0]
    else:
        if model == "zimage":
            wf["4"] = {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.0}}
            model_ref = ["4", 0]
        wf["6"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}}
    wf["8"] = {"class_type": "KSampler",
               "inputs": {"model": model_ref, "positive": ["5", 0], "negative": ["6", 0],
                          "latent_image": ["7", 0], "seed": seed, "steps": p["steps"], "cfg": 1.0,
                          "sampler_name": p["sampler"], "scheduler": p["scheduler"], "denoise": 1.0}}
    return wf
