#!/usr/bin/env python3
"""MiniMax-H3 checkpoint variants on the HyperFlow bench's prompts, sizes and seed:
the original (unpruned) bf16 weights against pruning and int8_convrot, so the
2x2 of {original, pruned} x {bf16, int8_convrot} can be read off one page.

    python3 bench_precision.py [--only CONFIG[,CONFIG]] [--scenes SCENE[,SCENE]]

The fourth corner, pruned int8_convrot (the ratified default), is the "h3"
config already in output/newmodels/hyperflow/results.json and is not re-run.
Results accumulate in $OUT/results.json (default output/newmodels/h3prec);
finished entries are skipped, so the script resumes. Each config starts with
/free and one cold run (model load included); every scene is then run warm.
"""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "workflows", "lib"))
sys.path.insert(0, HERE)
from comfy_client import Comfy  # noqa: E402
from lanes import RESULTS  # noqa: E402
import build_workflow as h3  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "hfb", os.path.join(REPO, "workflows", "hyperflow-h3-flash", "bench.py"))
hfb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hfb)

SEED = hfb.SEED
SCENES = hfb.SCENES
CONFIGS = {
    "h3_bf16": "minimax_h3_fl2va_bf16.safetensors",                 # original release
    "h3_int8": "minimax_h3_fl2va_int8_convrot.safetensors",         # original, quantized
    "h3_pruned_bf16": "minimax_h3_fl2va_pruned_bf16.safetensors",   # pruned, 16-bit
}


def make(cfg, scene, prefix):
    sid, prompt, w, hgt, first, last, _ = scene
    return h3.build(prompt, SEED, width=w, height=hgt, length=124, steps=20,
                    filename_prefix=prefix, mode="i2v" if first else "t2v",
                    first_frame=first, last_frame=last, unet=CONFIGS[cfg])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma list of configs")
    ap.add_argument("--scenes", default=None, help="comma list of scene ids")
    ap.add_argument("--out", default=os.path.join(RESULTS, "h3prec"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    resf = os.path.join(a.out, "results.json")
    results = json.load(open(resf)) if os.path.exists(resf) else {}
    c = Comfy()
    for f in ("h3_i2v_sarychev_704x576.png", "h3_flf2v_sarychev_pushin_704x576.png"):
        c.upload(os.path.join(hfb.ASSETS, f))

    cfgs = a.only.split(",") if a.only else list(CONFIGS)
    scenes = [s for s in SCENES if not a.scenes or s[0] in a.scenes.split(",")]
    for cfg in cfgs:
        todo = [s for s in scenes if "%s/%s" % (cfg, s[0]) not in results]
        if not todo:
            continue
        cold_key = "%s/_cold" % cfg
        if cold_key not in results:
            c.free()
            s = todo[0]
            wf = make(cfg, s, "newmodels/h3prec/_cold/%s_%s" % (cfg, s[0]))
            wf["15"]["inputs"]["noise_seed"] = SEED + 1
            wf["104"]["inputs"]["prompt"] = "Warm-up shot: " + wf["104"]["inputs"]["prompt"]
            r = c.run(wf)
            r["scene"] = s[0]
            results[cold_key] = r
            json.dump(results, open(resf, "w"), indent=1)
            print("COLD %-15s %-16s %s exec=%ss peak=%s %s" % (cfg, s[0], r["status"], r["exec_s"],
                  r["peak_vram_mib"], r.get("error") or ""), flush=True)
        for s in todo:
            key = "%s/%s" % (cfg, s[0])
            r = c.run(make(cfg, s, "newmodels/h3prec/%s/%s" % (cfg, s[0])))
            r.update(scene=s[0], config=cfg, width=s[2], height=s[3])
            results[key] = r
            json.dump(results, open(resf, "w"), indent=1)
            print("%-15s %-16s %s exec=%ss peak=%s %s" % (cfg, s[0], r["status"], r["exec_s"],
                  r["peak_vram_mib"], r.get("error") or ""), flush=True)


if __name__ == "__main__":
    main()
