#!/usr/bin/env python3
"""Run MiniMax-H3-Image over the P-H3-Image comparison prompts.

    LANE=1 python3 bench.py [--only CONFIG[,CONFIG]]

Same 21 prompts and seed (20261102) as workflows/p-h3-image/bench.py, verbatim,
no prompt expander, int8_convrot DiT + int8_convrot Qwen3-VL-32B text encoder, so the
columns sit next to Klein / Z-Image / Krea-2 / P-H3-Image on the comparison page:

  h3img_1mp   the prompt's own ~1 MP size (below the card's ~4 MP floor, for reference)
  h3img_4mp   ~4 MP, the t2i template's default canvas
  h3img_16mp  the card's recommended ~16 MP size

Results accumulate in output/newmodels/h3img/results.json and resume.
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
import build_workflow as h3i  # noqa: E402

SEED = 20261102
PROMPTS = os.path.join(REPO, "workflows", "p-h3-image", "prompts.json")
CONFIGS = {
    "h3img_1mp": lambda w, h: (w, h),
    "h3img_4mp": lambda w, h: h3i.size_for(w, h, 4.0),
    "h3img_16mp": h3i.size_16mp,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "h3img"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    resf = os.path.join(a.out, "results.json")
    results = json.load(open(resf)) if os.path.exists(resf) else {}
    prompts = json.load(open(PROMPTS))
    names = [n for n in prompts if not a.scenes or n in a.scenes.split(",")]
    c = Comfy()

    for cfg, sizer in CONFIGS.items():
        if a.only and cfg not in a.only.split(","):
            continue
        todo = [n for n in names if "%s/%s" % (cfg, n) not in results]
        if not todo:
            continue
        cold_key = "%s/_cold" % cfg
        for i, n in enumerate(todo):
            p = prompts[n]
            w, h = sizer(p["w"], p["h"])
            wf = h3i.build(p["prompt"], SEED, w, h, "int8", "int8", "newmodels/h3img/%s/%s" % (cfg, n))
            if i == 0 and cold_key not in results:
                # cold = model load + a throwaway prompt/seed so nothing is reused from cache
                c.free()
                warm = json.loads(json.dumps(wf))
                warm["5"]["inputs"]["prompt"] = "warm-up: a plain grey ceramic cup on a wooden table"
                warm["7"]["inputs"]["seed"] = SEED + 1
                r = c.run(warm)
                r.update(scene=n)
                results[cold_key] = r
                json.dump(results, open(resf, "w"), indent=1)
                print("COLD %-11s %-22s %s exec=%ss" % (cfg, n, r["status"], r["exec_s"]), flush=True)
            r = c.run(wf)
            r.update(scene=n, config=cfg, width=w, height=h)
            results["%s/%s" % (cfg, n)] = r
            json.dump(results, open(resf, "w"), indent=1)
            print("%-11s %-22s %s %sx%s exec=%ss peak=%s %s" % (cfg, n, r["status"], w, h, r["exec_s"],
                  r["peak_vram_mib"], r.get("error") or ""), flush=True)


if __name__ == "__main__":
    main()
