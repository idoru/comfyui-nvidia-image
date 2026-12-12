#!/usr/bin/env python3
"""Open-H3-Regenerate-2K on the HyperFlow bench's three 1344x768 scenes and seed.

    python3 bench.py [--only STAGE[,STAGE]] [--scenes SCENE[,SCENE]]

For each scene and draft source (H3 pruned int8 20 steps; pi-H3 4 steps):
  draft      1344x768 clip + cached AV latent (same seed as the other pages'
             1344x768 clips, so the H3 draft reproduces the HyperFlow page's)
  refine     2560x1440 Regenerate-2K pass(es), one per REFINES entry
  relayvsr   RelayVSR x2 of the draft (2688x1536), the plain-upscaler baseline
Results accumulate in $OUT/results.json (default output/newmodels/regen2k);
finished entries are skipped, so the script resumes. All runs are measured warm
except the first of each model, recorded under "<stage>/_cold".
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


rb = _load("rb", os.path.join(HERE, "build_workflow.py"))
hfb = _load("hfb", os.path.join(REPO, "workflows", "hyperflow-h3-flash", "bench.py"))
vsr = _load("vsr", os.path.join(REPO, "workflows", "relayvsr", "build_workflow.py"))

SEED = hfb.SEED
SCENES = [(s[0], s[1]) for s in hfb.SCENES if s[0].startswith("hd_")]
SOURCES = ["h3", "pi4"]
# refine config name -> build_refine kwargs
# Spark-Attn "speed" is 2.4x faster than dense on the 2K refine (169 vs 399 s per clip)
# at 38 dB from the dense output on the fox clip; dense runs on the H3 drafts as the reference.
REFINES = {"regen": ({"base": "pruned_int8", "lora": "full", "attn": "speed"}, SOURCES),
           "regen_dense": ({"base": "pruned_int8", "lora": "full", "attn": "dense"}, ["h3"]),
           # LoRA variants, all Spark "speed" like "regen"
           "regen_r128": ({"base": "pruned_int8", "lora": "r128", "attn": "speed"}, SOURCES),
           "regen_rkss576": ({"base": "pruned_int8", "lora": "rkss_r576", "attn": "speed"}, SOURCES),
           "regen_rkss64": ({"base": "pruned_int8", "lora": "rkss_r64", "attn": "speed"}, SOURCES),
           # ComfyUI 0.48.0: core spark-attn vs the Spark-H3 custom node, both rerun on the same image
           "regen_native": ({"base": "pruned_int8", "lora": "full", "attn": "native"}, ["h3"]),
           "regen_dense048": ({"base": "pruned_int8", "lora": "full", "attn": "dense"}, ["h3"])}
# (the Spark-H3 node itself no longer runs on 0.48.0: it builds core's SparseAttnPatch without the new
#  spark_attn argument; regen / regen_dense above are its 0.47.0 measurements)
# Open-H3-Regenerate-2K-IC (Ref2VA in-context LoRA) on the same drafts' MP4s
ICS = {"ic": ({"sampler": "up3", "attn": "speed"}, SOURCES),
       "ic_dense": ({"sampler": "up3", "attn": "dense"}, ["h3"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma list of stages: draft,refine,relayvsr,ic")
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--refines", default=None, help="comma list of REFINES keys")
    ap.add_argument("--ics", default=None, help="comma list of ICS keys")
    ap.add_argument("--out", default=os.path.join(RESULTS, "regen2k"))
    ap.add_argument("--results", default="results.json",
                    help="results file name in --out; drafts are read from results.json. Use one per "
                         "concurrent server so two runs don't overwrite each other")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    resf = os.path.join(a.out, a.results)
    drafts = json.load(open(os.path.join(a.out, "results.json"))) if a.results != "results.json" else None
    results = json.load(open(resf)) if os.path.exists(resf) else {}
    stages = a.only.split(",") if a.only else ["draft", "refine", "relayvsr"]
    scenes = [s for s in SCENES if not a.scenes or s[0] in a.scenes.split(",")]
    refines = a.refines.split(",") if a.refines else list(REFINES)
    ics = a.ics.split(",") if a.ics else list(ICS)
    c = Comfy()

    def draft(name):
        return (drafts or results).get("draft/%s" % name, {})

    def run(key, wf, **meta):
        if key in results:
            return results[key]
        r = c.run(wf)
        r.update(meta)
        results[key] = r
        json.dump(results, open(resf, "w"), indent=1)
        print("%-40s %s exec=%ss peak=%s %s" % (key, r["status"], r["exec_s"], r["peak_vram_mib"],
                                               (r.get("error") or "")[:300]), flush=True)
        return r

    for stage in stages:
        if stage == "draft":
            for src in SOURCES:
                for sid, prompt in scenes:
                    name = "%s_%s" % (src, sid)
                    run("draft/%s" % name, rb.build_draft(prompt, SEED, name, src), scene=sid, source=src)
        elif stage == "refine":
            for cfg in refines:
                kw, srcs = REFINES[cfg]
                for src in srcs:
                    for sid, prompt in scenes:
                        name = "%s_%s" % (src, sid)
                        if draft(name).get("status") != "success":
                            continue
                        run("%s/%s" % (cfg, name),
                            rb.build_refine(prompt, SEED, name, filename_prefix="newmodels/regen2k/%s/%s" % (cfg, name), **kw),
                            scene=sid, source=src, config=cfg)
        elif stage == "relayvsr":
            for src in SOURCES:
                for sid, _ in scenes:
                    name = "%s_%s" % (src, sid)
                    d = draft(name)
                    if d.get("status") != "success":
                        continue
                    up = c.upload(d["outputs"][0])
                    run("relayvsr/%s" % name, vsr.build(up, factor=2, filename_prefix="newmodels/regen2k/relayvsr/%s" % name),
                        scene=sid, source=src, config="relayvsr")
        elif stage == "ic":
            for cfg in ics:
                kw, srcs = ICS[cfg]
                for src in srcs:
                    for sid, prompt in scenes:
                        name = "%s_%s" % (src, sid)
                        d = draft(name)
                        if d.get("status") != "success" or "%s/%s" % (cfg, name) in results:
                            continue
                        up = c.upload(d["outputs"][0])
                        run("%s/%s" % (cfg, name),
                            rb.build_ic(up, prompt, SEED, filename_prefix="newmodels/regen2k/%s/%s" % (cfg, name), **kw),
                            scene=sid, source=src, config=cfg)


if __name__ == "__main__":
    main()
