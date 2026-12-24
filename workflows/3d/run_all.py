#!/usr/bin/env python3
"""Run every 3D builder once on the official template inputs and report time / VRAM / outputs.

    python3 run_all.py [--inputs DIR] [--only name,name] [--json results.json]

DIR holds the Comfy-Org workflow_templates input files listed in assets/fetch.txt;
by default they are fetched into assets/fetched/ on first use.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
sys.path.insert(0, HERE)
from comfy_client import Comfy  # noqa: E402
from fetch_assets import fetch  # noqa: E402
from lanes import path_recorder  # noqa: E402
import build_workflow as b  # noqa: E402

MV = {s: "3d_hunyuan3d_multiview_to_model_%s_image.png" % s for s in ("front", "left", "back", "right")}
MVT = {s: "3d_hunyuan3d_multiview_to_model_turbo_%s_view.png" % s for s in ("front", "left", "back", "right")}

JOBS = {
    "hunyuan3d_2.1": lambda u: b.hunyuan3d(u("3d_hunyuan3d-v2.1_input_image.png"), prefix="3d/bench/hunyuan3d_2.1"),
    "hunyuan3d_2.0": lambda u: b.hunyuan3d(u("3d_hunyuan3d_image_to_model_input_image.png"),
                                           ckpt="hunyuan3d-dit-v2_fp16.safetensors", resolution=3072,
                                           prefix="3d/bench/hunyuan3d_2.0"),
    "hunyuan3d_2.0_mv": lambda u: b.hunyuan3d_mv({k: u(v) for k, v in MV.items()}, prefix="3d/bench/hunyuan3d_2.0_mv"),
    "hunyuan3d_2.0_mv_turbo": lambda u: b.hunyuan3d_mv({k: u(v) for k, v in MVT.items() if k in ("front", "back")},
                                                       turbo=True, prefix="3d/bench/hunyuan3d_2.0_mv_turbo"),
    "pixal3d": lambda u: b.pixal3d(u("viking_wolf_rune_axe.png"), prefix="3d/bench/pixal3d", want_mesh=True),
    "trellis2": lambda u: b.pixal3d(u("viking_wolf_rune_axe.png"), structure="trellis2", prefix="3d/bench/trellis2"),
    "pixal3d_mv": None,  # needs the 4-view sheet split; see main()
    "idol": lambda u: b.splat(u("polar_bear_bass_player.png"), "idol", prefix="3d/bench/idol"),
    "triposplat": lambda u: b.splat(u("polar_bear_bass_player.png"), "triposplat", prefix="3d/bench/triposplat"),
    "moge_perspective": lambda u: b.moge_mesh(u("modern_living_room.png"), prefix="3d/bench/moge_room"),
    "moge_panorama": lambda u: b.moge_mesh(u("lego_street_panorama.png"), panorama=True, prefix="3d/bench/moge_pano"),
    "sam3d_body": lambda u: b.sam3d_body(u("woman_holding_water_glass.mp4"), prefix="3d/bench/sam3d_body"),
    "sam3d_body_bvh": lambda u: b.sam3d_body(u("woman_holding_water_glass.mp4"), fmt="bvh",
                                             prefix="3d/bench/sam3d_body"),
    "ultratex": lambda u: b.ultratex(u("viking_wolf_rune_axe.png"), prefix="3d/bench/ultratex"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", default=os.path.join(HERE, "assets", "fetched"))
    p.add_argument("--only")
    p.add_argument("--json", help="results file (default: results.json next to this script). Output paths are recorded absolute if this path is absolute, else relative to the repo")
    a = p.parse_args()
    record = path_recorder(a.json)
    a.json = a.json or os.path.join(HERE, "results.json")
    if a.inputs == p.get_default("inputs"):
        fetch(["3d"])
    c = Comfy()
    up = lambda name: c.upload(os.path.join(a.inputs, name), subfolder="3d_bench")  # noqa: E731
    # the 4-view character sheet is pre-split on the host (crop boxes from the template)
    sheet_views = {}
    for side, box in (("front", (0, 1669)), ("left", (1652, 1492)), ("back", (3182, 1476)), ("right", (4728, 1608))):
        out = os.path.join(a.inputs, "_sheet_%s.png" % side)
        if not os.path.exists(out):
            os.system("ffmpeg -v error -y -i %s -vf crop=%d:2688:%d:0 %s" % (
                os.path.join(a.inputs, "character_turnaround_4view_sheet.png"), box[1], box[0], out))
        sheet_views[side] = "_sheet_%s.png" % side
    JOBS["pixal3d_mv"] = lambda u: b.pixal3d_mv({k: u(v) for k, v in sheet_views.items()},
                                                prefix="3d/bench/pixal3d_mv")
    names = a.only.split(",") if a.only else list(JOBS)
    rows = json.load(open(a.json)) if os.path.exists(a.json) else {}
    for n in names:
        wf = JOBS[n](up)
        r = c.run(wf)
        rows[n] = {k: r.get(k) for k in ("status", "exec_s", "peak_vram_mib", "outputs", "error")}
        rows[n]["outputs"] = [record(o) for o in rows[n]["outputs"] or []]
        json.dump(rows, open(a.json, "w"), indent=1)
        print("%-24s %-8s %8s s  %6s MiB  %s" % (n, r["status"], r["exec_s"], r["peak_vram_mib"],
                                               " ".join(os.path.basename(o) for o in r["outputs"])), flush=True)
        if r["status"] != "success":
            print(json.dumps(r.get("error")), r.get("traceback", "")[-1500:], flush=True)


if __name__ == "__main__":
    main()
