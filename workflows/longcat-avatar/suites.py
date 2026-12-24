"""LongCat-Video-Avatar regression check for ../run.py (results: <output>/newmodels/m048/regress.json).

The model runs on an open-PR patch to ComfyUI (patches/), so re-check it on
every ComfyUI bump.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from jobs import Job, load  # noqa: E402,F401

INPUTS = os.path.join(HERE, "assets")

# ============================================================================ regressions on the 0.48.0 image
def regress_jobs():
    """LongCat-Video-Avatar runs on an open-PR patch; re-check it on every ComfyUI bump."""
    lc = load("longcat-avatar")
    lin = INPUTS
    return [Job("regress/longcat_1seg", lambda c: lc.build(
        c.up(os.path.join(lin, "portrait_old_man_576x768.png")), c.up(os.path.join(lin, "jfk_3.72s.wav")),
        "An old man speaks to the camera with a calm, serious expression.", 576, 768, 1, seed=1, prefix="m048/regress/longcat_1seg"),
        segments=1)]


SUITES = {"regress": regress_jobs}
