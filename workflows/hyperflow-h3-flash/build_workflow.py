#!/usr/bin/env python3
"""Build an API-format ComfyUI prompt for HyperFlow H3 Flash (t2v / i2v / flf2v).

HyperFlow H3 Flash is Video Rebirth's pruned (47 of 50 blocks), low-rank
factored, few-step distillation of MiniMax-H3's fl2va transformer. It runs
through ComfyUI's native H3 graph -- same text encoder, VAEs and
MiniMaxH3ImageToVideo conditioner -- with two swaps, both from the
ComfyUI-HyperFlow-Flash custom node:

  UNETLoader     -> HyperFlowGGUFLoader   (GGUF + two-time (t, r) patch)
  BasicScheduler -> HyperFlowSigmas       (4 / 6 / 8-step grid, pre-shifted)

and euler instead of res_multistep. There is no CFG in either graph (both use
BasicGuider), so step count is the whole speed story. This builder reuses
../minimax-h3/build_workflow.py so the two graphs differ only in those nodes.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "minimax-h3"))
import build_workflow as h3  # noqa: E402

QUANTS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q3_K_M")


def gguf_name(quant, task="fl2va"):
    return "minimax_h3_%s_hyperflow_flash_14b-%s.gguf" % (task, quant)


def build(prompt, seed, width=1344, height=768, length=124, steps=6, quant="Q8_0",
          filename_prefix="video/HyperFlow_Flash", first_frame=None, last_frame=None,
          weights_in="auto"):
    if steps not in (4, 6, 8):
        raise ValueError("HyperFlow H3 Flash samples 4, 6 or 8 steps")
    if quant not in QUANTS:
        raise ValueError("quant must be one of %s" % (QUANTS,))
    mode = "i2v" if (first_frame or last_frame) else "t2v"
    wf = h3.build(prompt, seed, width=width, height=height, length=length,
                  sampler="euler", filename_prefix=filename_prefix, mode=mode,
                  first_frame=first_frame, last_frame=last_frame)
    wf["6"] = {"class_type": "HyperFlowGGUFLoader",
               "inputs": {"unet_name": gguf_name(quant), "weights_in": weights_in}}
    wf["9"] = {"class_type": "HyperFlowSigmas",
               "inputs": {"model": ["6", 0], "steps": steps}}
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
    p.add_argument("--steps", type=int, choices=[4, 6, 8], default=6)
    p.add_argument("--quant", choices=QUANTS, default="Q8_0")
    p.add_argument("--weights-in", choices=["auto", "ram", "disk"], default="auto")
    p.add_argument("--first-frame", default=None, help="filename in ComfyUI/input")
    p.add_argument("--last-frame", default=None, help="filename in ComfyUI/input")
    p.add_argument("--prefix", default="video/HyperFlow_Flash")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()
    length = a.length or (h3.snap_length(a.seconds) if a.seconds else 124)
    if length % 17 != 5:
        p.error("length must satisfy length %% 17 == 5 (got %d)" % length)
    wf = build(a.prompt, a.seed, a.width, a.height, length, a.steps, a.quant, a.prefix,
               a.first_frame, a.last_frame, a.weights_in)
    js = json.dumps(wf, indent=2)
    if a.out == "-":
        print(js)
    else:
        open(a.out, "w").write(js + "\n")


if __name__ == "__main__":
    main()
