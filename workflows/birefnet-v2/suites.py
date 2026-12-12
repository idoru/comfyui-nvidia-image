"""BiRefNet v1 vs v2 cutouts for ../run.py (results: <output>/newmodels/m048/birefnet.json).

Five of the six stills are Ideogram 4.6 renders (suite `ideogram`); the sixth is the
template's own snowboarder.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from jobs import Job, load  # noqa: E402,F401

b = load("birefnet-v2")
INPUTS = os.path.join(HERE, "assets", "fetched")

# ============================================================================ BiRefNet
BRN_INPUTS = {"curly_hair": "ideo/int8_mp/in_curly_hair", "bicycle": "ideo/int8_mp/in_bicycle",
              "gecko": "ideo/int8_mp/in_gecko", "perfume": "ideo/int8_mp/in_perfume",
              "samoyed": "ideo/int8_mp/in_samoyed", "snowboarder": "snowboarder_airborne.png"}


def birefnet_jobs():
    J = []

    def src(c, s):
        return c.up_out(s) if s.startswith("ideo/") else c.up(s)
    for name, s in BRN_INPUTS.items():
        deps = [s] if s.startswith("ideo/") else []
        for model in b.BIREFNET:
            J.append(Job("brn/%s/%s_1024" % (name, model), lambda c, s=s, model=model, name=name: b.birefnet(
                src(c, s), model, 1024, prefix="m048/birefnet/%s_%s_1024" % (name, model)),
                deps=deps, image=name, model=model, resolution=1024))
        for model in ("v2_dis5k", "v2_hrsod"):
            J.append(Job("brn/%s/%s_2048" % (name, model), lambda c, s=s, model=model, name=name: b.birefnet(
                src(c, s), model, 2048, prefix="m048/birefnet/%s_%s_2048" % (name, model)),
                deps=deps, image=name, model=model, resolution=2048))
    return J


SUITES = {"birefnet": birefnet_jobs}
