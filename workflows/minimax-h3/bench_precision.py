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

    python3 bench_precision.py --steps 40,50   # the same clips at more sampling steps, all four corners

repeats every scene at those step counts for all four checkpoints (pruned int8_convrot included), on
both lanes at once (a lane keeps its loaded checkpoint while it has clips left, then helps with the
checkpoint that has most left; each load gets its own cold run). Only clips that exist at 20 steps are
repeated: the four style prompts are original bf16 and pruned int8 only.
Results go to $OUT/results_steps.json as "<config>/<scene>@<steps>", so the 20-step results that the
other pages read are untouched. A checkpoint is not loaded while the host has under 20 GiB available.

    python3 bench_precision.py --steps 40,50 --liteca

repeats the text-to-video scenes at those step counts with LiteCa feature caching (nodes/liteca_h3,
the paper's MiniMax-H3 setting: rank 3, full compute on steps 0-7 and every 5th step after, TTC),
into $OUT/results_liteca.json with the same keys. Needs the LiteCaH3 node on both lanes.
"""
import argparse
import importlib.util
import json
import os
import sys
import threading
import time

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
# --steps runs the fourth corner too; its 20-step clips are the hyperflow bench's "h3"
STEP_CONFIGS = dict(CONFIGS, h3=h3.UNET_FL2VA)
INPUTS = ("h3_i2v_sarychev_704x576.png", "h3_flf2v_sarychev_pushin_704x576.png")


def make(cfg, scene, prefix, steps=20, liteca=None):
    sid, prompt, w, hgt, first, last, _ = scene
    return h3.build(prompt, SEED, width=w, height=hgt, length=124, steps=steps,
                    filename_prefix=prefix, mode="i2v" if first else "t2v",
                    first_frame=first, last_frame=last, unet=STEP_CONFIGS[cfg], liteca=liteca)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma list of configs")
    ap.add_argument("--scenes", default=None, help="comma list of scene ids")
    ap.add_argument("--out", default=os.path.join(RESULTS, "h3prec"))
    ap.add_argument("--steps", default=None, help="comma list of step counts: run those for all four checkpoints")
    ap.add_argument("--liteca", action="store_true",
                    help="with --steps: sample with LiteCa feature caching (nodes/liteca_h3, paper's H3 setting); "
                         "text-to-video scenes only, results in results_liteca.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.steps:
        return steps_main(a, [int(x) for x in a.steps.split(",")])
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


def mem_available_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def steps_main(a, step_list):
    resf = os.path.join(a.out, "results_liteca.json" if a.liteca else "results_steps.json")
    liteca = {} if a.liteca else None
    sub = "s%dlc" if a.liteca else "s%d"
    results = json.load(open(resf)) if os.path.exists(resf) else {}
    lock = threading.Lock()
    scenes = [s for s in SCENES if (not a.scenes or s[0] in a.scenes.split(","))
              and not (a.liteca and (s[4] or s[5]))]  # LiteCa-H3 is text-to-video only
    only = a.only.split(",") if a.only else None

    def save(key, r, line):
        with lock:
            results[key] = r
            json.dump(results, open(resf, "w"), indent=1)
            print(time.strftime("%H:%M:%S"), line, "host RAM free %.0f GiB" % mem_available_gib(), flush=True)

    # only the clips the page has at 20 steps: the style prompts exist for original bf16 and pruned int8 only
    have = set(k for k, v in json.load(open(os.path.join(a.out, "results.json"))).items() if v.get("status") == "success")
    have |= set(k for k, v in json.load(open(os.path.join(RESULTS, "hyperflow", "results.json"))).items()
                if k.startswith("h3/") and v.get("status") == "success")
    jobs = [(cfg, st, s) for cfg in STEP_CONFIGS if not only or cfg in only for st in step_list for s in scenes
            if "%s/%s" % (cfg, s[0]) in have and "%s/%s@%d" % (cfg, s[0], st) not in results]
    print(len(jobs), "clips to render", flush=True)

    def take(loaded):
        """The next job: the loaded checkpoint's if any are left, else the checkpoint with most left."""
        with lock:
            if not jobs:
                return None
            mine = [j for j in jobs if j[0] == loaded]
            if not mine:
                left = {}
                for j in jobs:
                    left[j[0]] = left.get(j[0], 0) + 1
                best = max(left, key=left.get)
                mine = [j for j in jobs if j[0] == best]
            jobs.remove(mine[0])
            return mine[0]

    def lane_worker(n):
        c = Comfy(lane_no=n)
        for f in INPUTS:
            c.upload(os.path.join(hfb.ASSETS, f))
        loaded = None
        while True:
            j = take(loaded)
            if not j:
                break
            cfg, st, s = j
            if cfg != loaded:
                c.free()
                while mem_available_gib() < 20:  # the other lane may be loading a 60 GiB checkpoint
                    time.sleep(10)
                wf = make(cfg, s, "newmodels/h3prec/%s/_cold/%s_%s_lane%d" % (sub % st, cfg, s[0], n), st, liteca)
                wf["15"]["inputs"]["noise_seed"] = SEED + 1
                wf["104"]["inputs"]["prompt"] = "Warm-up shot: " + wf["104"]["inputs"]["prompt"]
                r = c.run(wf)
                r.update(scene=s[0], steps=st, lane=n)
                save("%s/_cold@%d/lane%d" % (cfg, st, n), r, "COLD lane %d %-15s %3d steps %-15s %s exec=%ss" % (
                    n, cfg, st, s[0], r["status"], r["exec_s"]))
                loaded = cfg
            r = c.run(make(cfg, s, "newmodels/h3prec/%s/%s/%s" % (sub % st, cfg, s[0]), st, liteca))
            r.update(scene=s[0], config=cfg, steps=st, width=s[2], height=s[3], lane=n)
            save("%s/%s@%d" % (cfg, s[0], st), r, "lane %d %-15s %3d steps %-15s %s exec=%ss peak=%s %s" % (
                n, cfg, st, s[0], r["status"], r["exec_s"], r["peak_vram_mib"], r.get("error") or ""))
        c.free()

    ts = [threading.Thread(target=lane_worker, args=(n,)) for n in (0, 1)]
    [t.start() for t in ts]
    [t.join() for t in ts]


if __name__ == "__main__":
    main()
