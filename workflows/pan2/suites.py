"""PAN2 vs FastPAN2 for ../run.py (results: <output>/newmodels/m048/pan2.json).

Captions are in captions.py; two scenes start from an Ideogram 4.6 still (suite
`ideogram`), one from the template's plaza (cropped to 16:9, assets/).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from jobs import Job, load  # noqa: E402,F401

b = load("pan2")
cap = load("pan2", "captions")
INPUTS = os.path.join(HERE, "assets")

# ============================================================================ PAN2
def pan2_jobs():
    J = []
    for n, d in cap.CAPTIONS.items():
        for variant in ("fast", "full"):
            img = d.get("image")
            dep = [img] if img and img.startswith("ideo/") else []
            J.append(Job("pan2/%s/%s" % (variant, n), lambda c, d=d, variant=variant, n=n: b.pan2(
                cap.ser(d["caption"]), cap.negative(5.0),
                image=(c.up_out(d["image"]) if d["image"].startswith("ideo/") else c.up(d["image"])) if d.get("image") else None,
                seconds=5.0, variant=variant, prefix="m048/pan2/%s_%s" % (variant, n)),
                deps=dep, variant=variant, scene=n, request=d["request"], caption=d["caption"]))
    return J


SUITES = {"pan2": pan2_jobs}
