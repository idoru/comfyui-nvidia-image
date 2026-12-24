"""Ideogram 4.6 and Ming-Image 0.2 columns of the 22-prompt image comparison, for ../run.py
(results: <output>/newmodels/m048/ph3.json; the other columns come from bench.py).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from jobs import Job, load  # noqa: E402,F401

ideo = load("ideogram-4.6")
ming = load("ming-image")

# ============================================================================ the 22-prompt image comparison (ph3.html)
def ph3_jobs():
    prompts = json.load(open(os.path.join(HERE, "prompts.json")))
    seed = 20261102  # workflows/p-h3-image/bench.py SEED
    J = []
    builders = {
        "ideogram46": lambda p, w, h, pre: ideo.ideogram(p, w, h, seed=seed, mp_seed=seed, prefix=pre),
        # the grid's rule is "prompt verbatim, no upsampler": this is the like-for-like Ideogram column
        "ideogram46_raw": lambda p, w, h, pre: ideo.ideogram(p, w, h, magic=False, seed=seed, prefix=pre),
        "ming02": lambda p, w, h, pre: ming.ming_t2i(p, "0.2", w, h, seed=seed, prefix=pre),
    }
    for cfg, fn in builders.items():
        first = next(iter(prompts))
        p0 = prompts[first]
        J.append(Job("%s/_cold" % cfg, lambda c, fn=fn, p0=p0, cfg=cfg: fn(p0["prompt"], p0["w"], p0["h"], "newmodels/ph3/%s/_cold" % cfg),
                     config=cfg, scene=first, width=p0["w"], height=p0["h"], cold=True))
        for n, p in prompts.items():
            J.append(Job("%s/%s" % (cfg, n), lambda c, fn=fn, p=p, n=n, cfg=cfg: fn(p["prompt"], p["w"], p["h"], "newmodels/ph3/%s/%s" % (cfg, n)),
                         config=cfg, scene=n, width=p["w"], height=p["h"]))
    return J


SUITES = {"ph3": ph3_jobs}
