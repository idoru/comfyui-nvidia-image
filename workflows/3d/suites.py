"""Direct3D-V3 mesh refinement for ../run.py (results: <output>/newmodels/m048/direct3d.json).

Each object is refined twice: conditioned on a clay render of the same view (an
Ideogram 4.6 edit, suite `ideogram`) and on the RGB image itself. The 3D builders'
own benchmark is run_all.py.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from jobs import Job, load  # noqa: E402,F401

b = load("3d")
INPUTS = os.path.join(HERE, "assets", "fetched")
AXE = os.path.join(INPUTS, "viking_wolf_rune_axe.png")

# ============================================================================ Direct3D-V3
def direct3d_jobs():
    J = []
    for n, rgb, clay in (("axe", AXE, "ideo/clay_axe"), ("helmet", "ideo/int8_mp/in_helmet", "ideo/clay_helmet_s2")):
        def rgb_up(c, rgb=rgb):
            return c.up_out(rgb) if rgb.startswith("ideo/") else c.up(rgb)
        deps = [clay] + ([rgb] if rgb.startswith("ideo/") else [])
        J.append(Job("d3d/%s/clay" % n, lambda c, rgb_up=rgb_up, clay=clay, n=n: b.direct3d_v3(
            rgb_up(c), c.up_out(clay, r"^(?!.*_raw_)"), prefix="m048/direct3d/%s_clay" % n), deps=deps, obj=n, cond="clay"))
        J.append(Job("d3d/%s/rgb" % n, lambda c, rgb_up=rgb_up, n=n: b.direct3d_v3(
            rgb_up(c), rgb_up(c), prefix="m048/direct3d/%s_rgb" % n), deps=deps, obj=n, cond="rgb"))
    return J


SUITES = {"direct3d": direct3d_jobs}
