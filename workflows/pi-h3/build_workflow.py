#!/usr/bin/env python3
"""Build an API-format ComfyUI prompt for pi-H3 (2 / 4-step MiniMax-H3, t2v / i2v / FLF2V).

pi-H3 (Lakonik/pi-H3, ComfyUI-piFlow) distills MiniMax-H3's fl2va transformer
into a 2- or 4-step policy-based flow sampler, as an adapter on the stock
minimax_h3_fl2va_pruned_int8_convrot UNET. Flattened from upstream's
workflows/pi-H3-{DWD-,}Spark-SM120.json (piFlow e0ca46f), whose two subgraphs
("pi-H3 Adapter", "Frame Count") are inlined here:

  UNETLoader -> Load LakonLab Adapter (2 or 4-step) -> MiniMaxH3SigmaShift 12/3
             -> BlockSparseAttention spark-attn 20%     [--attn native, the default]
                (upstream used the ComfyUI-Spark-H3 node, [--attn spark]; it no longer runs on
                 ComfyUI 0.48.0 and is not in the image)
             -> pi-Flow Scheduler (steps, max_raw_t 0.93 | 0.96, final 0.6)
  euler, BasicGuider (no CFG), same MiniMaxH3ImageToVideo conditioner as H3.

DWD adapters predict pixels at the last step, so the video skips the VAE
decoder ("DWD Decode" on the latent); the non-DWD adapters decode with the
video VAE like plain H3. Audio always goes through the audio VAE.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "minimax-h3"))
import build_workflow as h3  # noqa: E402

ADAPTERS = {
    (2, True): "pi_h3_2step_dwd_adapter_int8_convrot.safetensors",
    (4, True): "pi_h3_4step_dwd_adapter_int8_convrot.safetensors",
    (2, False): "pi_h3_2step_adapter/diffusion_pytorch_model.safetensors",
    (4, False): "pi_h3_4step_adapter/diffusion_pytorch_model.safetensors",
}
MAX_RAW_T = {2: 0.93, 4: 0.96}

# MiniMaxH3SparkAttentionSM120 as upstream ships it ('speed': every step sparse).
SPARK = {"mode": "speed", "warmup_mode": "warmup_ratio", "warmup_ratio": 0.0,
         "warmup_steps": 4, "topk_mode": "topk_ratio", "topk_ratio": 0.2,
         "topk_blocks": 228, "dense_layers": 0, "min_tokens": 12288, "strict": True,
         "dense_backend": "inherit", "tail_granularity": "query",
         "reblock_layout": "q_reuse_k", "sparse_scope": "target-video",
         "producer_chunk": 16384, "chunk_path": "none"}


def build(prompt, seed, width=1344, height=768, length=124, steps=2, dwd=True,
          attn="native", filename_prefix="video/pi-H3", first_frame=None, last_frame=None):
    if steps not in (2, 4):
        raise ValueError("pi-H3 adapters are 2 or 4 steps")
    if attn not in ("spark", "native", "dense"):
        raise ValueError("attn must be spark (Spark-H3 node), native (core spark-attn) or dense")
    mode = "i2v" if (first_frame or last_frame) else "t2v"
    wf = h3.build(prompt, seed, width=width, height=height, length=length,
                  sampler="euler", filename_prefix=filename_prefix, mode=mode,
                  first_frame=first_frame, last_frame=last_frame)
    wf["30"] = {"class_type": "Load LakonLab Adapter",
                "inputs": {"model": ["6", 0], "adapter_name": ADAPTERS[(steps, dwd)],
                           "adapter_strength": 1.0}}
    wf["31"] = {"class_type": "MiniMaxH3SigmaShift",
                "inputs": {"model": ["30", 0], "shift_video": 12.0, "shift_audio": 3.0}}
    model = ["31", 0]
    if attn == "spark":
        wf["32"] = {"class_type": "MiniMaxH3SparkAttentionSM120",
                    "inputs": dict(SPARK, model=model, steps=steps)}
        model = ["32", 0]
    elif attn == "native":  # core BlockSparseAttention spark-attn, set up like the Spark-H3 preset
        wf["32"] = {"class_type": "BlockSparseAttention",
                    "inputs": {"model": model, "selection": "spark-attn", "selection.keep_percent": 20.0,
                               "start_percent": 0.0, "end_percent": 1.0, "dense_blocks": "", "min_tokens": 12288,
                               "extra_tokens": 256, "sink_conditioning": "exact_kv_and_rows", "verbose": False}}
        model = ["32", 0]
    wf["9"] = {"class_type": "pi-Flow Scheduler",
               "inputs": {"model": model, "steps": steps, "min_raw_t": 0.0,
                          "max_raw_t": MAX_RAW_T[steps], "final_step_size_scale": 0.6}}
    wf["16"]["inputs"]["model"] = model
    if dwd:
        wf["10"] = {"class_type": "DWD Decode", "inputs": {"samples": ["14", 0]}}
    return wf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--width", type=int, default=1344)
    p.add_argument("--height", type=int, default=768)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--length", type=int, default=None, help="frame count, must be 17k+5")
    g.add_argument("--seconds", type=float, default=None)
    p.add_argument("--steps", type=int, choices=[2, 4], default=2)
    p.add_argument("--no-dwd", action="store_true", help="non-DWD adapter + VAE decode")
    p.add_argument("--attn", choices=["native", "spark", "dense"], default="native",
                   help="native: core spark-attn (ComfyUI >= 0.48.0); spark: the retired Spark-H3 node")
    p.add_argument("--first-frame", default=None, help="filename in ComfyUI/input")
    p.add_argument("--last-frame", default=None, help="filename in ComfyUI/input")
    p.add_argument("--prefix", default="video/pi-H3")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()
    length = a.length or (h3.snap_length(a.seconds) if a.seconds else 124)
    if length % 17 != 5:
        p.error("length must satisfy length %% 17 == 5 (got %d)" % length)
    wf = build(a.prompt, a.seed, a.width, a.height, length, a.steps, not a.no_dwd, a.attn,
               a.prefix, a.first_frame, a.last_frame)
    js = json.dumps(wf, indent=2)
    if a.out == "-":
        print(js)
    else:
        open(a.out, "w").write(js + "\n")


if __name__ == "__main__":
    main()
