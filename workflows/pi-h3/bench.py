#!/usr/bin/env python3
"""Benchmark pi-H3 on the HyperFlow bench's prompts, sizes and seed, so every clip
lines up against the H3 (20 steps) and Flash runs already in
output/newmodels/hyperflow/results.json.

    python3 bench.py [--only CONFIG[,CONFIG]] [--scenes SCENE[,SCENE]]

Results accumulate in $OUT/results.json (default output/newmodels/pih3);
finished entries are skipped, so the script can be re-run to resume. Each
config starts with /free and one cold run (model load included, recorded as
"cold"); every scene is then run warm.
"""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "workflows", "lib"))
from comfy_client import Comfy  # noqa: E402
from lanes import RESULTS  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pih3 = _load("pih3", os.path.join(HERE, "build_workflow.py"))
hfb = _load("hfb", os.path.join(REPO, "workflows", "hyperflow-h3-flash", "bench.py"))

SEED = hfb.SEED
ASSETS = hfb.ASSETS

# name -> build() kwargs
CONFIGS = {
    "pi2": {"steps": 2, "dwd": True, "attn": "spark"},
    "pi4": {"steps": 4, "dwd": True, "attn": "spark"},
    "pi2_vae": {"steps": 2, "dwd": False, "attn": "spark"},
    "pi2_dense": {"steps": 2, "dwd": True, "attn": "dense"},
    "pi2_native": {"steps": 2, "dwd": True, "attn": "native"},  # ComfyUI 0.48.0 core spark-attn
    "pi4_native": {"steps": 4, "dwd": True, "attn": "native"},  # ComfyUI 0.48.0 core spark-attn
    "pi2_spark048": {"steps": 2, "dwd": True, "attn": "spark"},  # Spark-H3 node, rerun on the 0.48.0 image
    "pi2_dense048": {"steps": 2, "dwd": True, "attn": "dense"},  # dense baseline re-measured on 0.48.0
}
# hyperflow scenes, with pi-H3 configs: everything at 864x480 / 704x576,
# only the two DWD+Spark configs at 1344x768
SCENES = [s[:6] + ((["pi2", "pi4"] if s[0].startswith("hd_") else list(CONFIGS)),)
          for s in hfb.SCENES]


def make(cfg, scene, prefix):
    sid, prompt, w, hgt, first, last, _ = scene
    return pih3.build(prompt, SEED, width=w, height=hgt, length=124, filename_prefix=prefix,
                      first_frame=first, last_frame=last, **CONFIGS[cfg])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma list of configs")
    ap.add_argument("--scenes", default=None, help="comma list of scene ids")
    ap.add_argument("--out", default=os.path.join(RESULTS, "pih3"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    resf = os.path.join(a.out, "results.json")
    results = json.load(open(resf)) if os.path.exists(resf) else {}
    c = Comfy()
    for f in ("h3_i2v_sarychev_704x576.png", "h3_flf2v_sarychev_pushin_704x576.png"):
        c.upload(os.path.join(ASSETS, f))

    cfgs = a.only.split(",") if a.only else list(CONFIGS)
    scenes = [s for s in SCENES if not a.scenes or s[0] in a.scenes.split(",")]
    for cfg in cfgs:
        todo = [s for s in scenes if cfg in s[6] and "%s/%s" % (cfg, s[0]) not in results]
        if not todo:
            continue
        cold_key = "%s/_cold" % cfg
        if cold_key not in results:
            c.free()
            # cold = model load + a throwaway prompt/seed, so nothing it computes
            # (text conditioning included) is served from cache to the measured runs
            s = todo[0]
            wf = make(cfg, s, "newmodels/pih3/_cold/%s_%s" % (cfg, s[0]))
            wf["15"]["inputs"]["noise_seed"] = SEED + 1
            wf["104"]["inputs"]["prompt"] = "Warm-up shot: " + wf["104"]["inputs"]["prompt"]
            r = c.run(wf)
            r["scene"] = s[0]
            results[cold_key] = r
            json.dump(results, open(resf, "w"), indent=1)
            print("COLD %-10s %-16s %s exec=%ss peak=%s" % (cfg, s[0], r["status"], r["exec_s"],
                                                            r["peak_vram_mib"]), flush=True)
        for s in todo:
            key = "%s/%s" % (cfg, s[0])
            r = c.run(make(cfg, s, "newmodels/pih3/%s/%s" % (cfg, s[0])))
            r.update(scene=s[0], config=cfg, width=s[2], height=s[3])
            results[key] = r
            json.dump(results, open(resf, "w"), indent=1)
            print("%-10s %-16s %s exec=%ss peak=%s %s" % (cfg, s[0], r["status"], r["exec_s"],
                  r["peak_vram_mib"], r.get("error") or ""), flush=True)


if __name__ == "__main__":
    main()
