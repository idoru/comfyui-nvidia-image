#!/usr/bin/env python3
"""Benchmark P-H3-Image against FLUX.3 Klein, Z-Image Turbo and Krea-2 Turbo.

    python3 bench.py [--only CONFIG[,CONFIG]]

Prompts and sizes are the 21 of the klein3 precision study (prompts.json next
to this file): detailed, already-"upsampled" prompts at ~1 MP and assorted
aspect ratios, seed 20261102. Every model runs them verbatim at those sizes;
P-H3-Image additionally runs at ~4 MP and at its recommended 8 MP. A separate
"short" set checks P-H3-Image's prompt upsampler on one-line requests.

Results accumulate in $OUT/results.json and resume like the H3 bench.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "workflows", "lib"))
sys.path.insert(0, HERE)
from comfy_client import Comfy  # noqa: E402
from lanes import RESULTS  # noqa: E402
import build_workflow as ph3  # noqa: E402
import compare_models  # noqa: E402

SEED = 20261102
SHORT = {
    "short_neon": "A neon sign that says \"OPEN 24/7\" above a ramen shop at night in the rain, cinematic photo",
    "short_lighthouse": "a lighthouse keeper's cat asleep on a windowsill during a storm",
    "short_market": "busy spice market in Marrakech, overhead view",
    "short_robot": "a vintage tin toy robot repairing a pocket watch, macro shot",
}


def configs():
    return {
        "klein": lambda n, p, w, h, pre: compare_models.build("klein", p, SEED, w, h, pre),
        "zimage": lambda n, p, w, h, pre: compare_models.build("zimage", p, SEED, w, h, pre),
        "krea2": lambda n, p, w, h, pre: compare_models.build("krea2", p, SEED, w, h, pre),
        "ph3_1mp": lambda n, p, w, h, pre: ph3.build(p, SEED, w, h, "int8", False, pre),
        "ph3_4mp": lambda n, p, w, h, pre: ph3.build(p, SEED, *ph3.size_for(w, h, 4.0), "int8", False, pre),
        "ph3_8mp": lambda n, p, w, h, pre: ph3.build(p, SEED, *ph3.size_8mp(w, h), "int8", False, pre),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "ph3"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    resf = os.path.join(a.out, "results.json")
    results = json.load(open(resf)) if os.path.exists(resf) else {}
    prompts = json.load(open(os.path.join(HERE, "prompts.json")))
    c = Comfy()
    cfgs = configs()
    names = [n for n in prompts if not a.scenes or n in a.scenes.split(",")]

    jobs = [(cfg, n) for cfg in cfgs for n in names]
    # prompt-upsampler check: short one-line requests at 8 MP 1:1, with and without it
    for n in SHORT:
        if not a.scenes or n in a.scenes.split(","):
            jobs += [("ph3_short_raw", n), ("ph3_short_ups", n)]
    only = a.only.split(",") if a.only else None

    for cfg in dict.fromkeys(j[0] for j in jobs):
        if only and cfg not in only:
            continue
        todo = [n for (cc, n) in jobs if cc == cfg and "%s/%s" % (cfg, n) not in results]
        if not todo:
            continue
        cold_key = "%s/_cold" % cfg
        first = True
        for n in todo:
            if n in SHORT:
                ups = cfg == "ph3_short_ups"
                w = h = 2912
                wf = ph3.build(SHORT[n], SEED, w, h, "int8", ups, "newmodels/ph3/%s/%s" % (cfg, n))
            else:
                p = prompts[n]
                wf = cfgs[cfg](n, p["prompt"], p["w"], p["h"], "newmodels/ph3/%s/%s" % (cfg, n))
                w = wf.get("5", {}).get("inputs", {}).get("width") if cfg.startswith("ph3") else p["w"]
                h = wf.get("5", {}).get("inputs", {}).get("height") if cfg.startswith("ph3") else p["h"]
            if first and cold_key not in results:
                # cold = model load + a throwaway prompt/seed, so nothing it computes
                # (conditioning included) is reused from cache by the measured runs
                c.free()
                warm = json.loads(json.dumps(wf))
                for node in warm.values():
                    i = node["inputs"]
                    for k in ("noise_seed", "seed"):
                        if k in i:
                            i[k] = SEED + 1
                    for k in ("text", "prompt"):
                        if isinstance(i.get(k), str):
                            i[k] = "warm-up: a plain grey ceramic cup on a wooden table"
                r = c.run(warm)
                r.update(scene=n)
                results[cold_key] = r
                print("COLD %-14s %-22s %s exec=%ss" % (cfg, n, r["status"], r["exec_s"]), flush=True)
            first = False
            key = "%s/%s" % (cfg, n)
            r = c.run(wf)
            r.update(scene=n, config=cfg, width=w, height=h)
            results[key] = r
            json.dump(results, open(resf, "w"), indent=1)
            print("%-14s %-22s %s %sx%s exec=%ss peak=%s %s" % (cfg, n, r["status"], w, h, r["exec_s"],
                  r["peak_vram_mib"], r.get("error") or ""), flush=True)


if __name__ == "__main__":
    main()
