#!/usr/bin/env python3
"""Upscale a set of stills with every method in build_workflow.py and score them.

    python3 bench.py --set DIR --methods relayvsr_x4,esrgan,lanczos --factor 4 [--json out.json]

DIR holds gt/<name>.png (ground truth) and lr4/<name>.png, lr2/<name>.png (the
ground truth area-downscaled by 4 / 2). Each method upscales lrN back to the
ground-truth size and is scored with ffmpeg:

  psnr / ssim   against the ground truth (full reference). Generative upscalers
                that invent plausible detail score *lower* than a soft resize on
                these, so read them as "did it move structure", not "is it
                better"; judge texture from the crops.
  exec_s        server-side execution time (warm unless --cold).
  peak_vram     whole card, from nvidia-smi (includes other processes).

Results are appended to --json as a list of dicts (one per image x method),
so runs on different servers/days can be merged.
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "workflows", "lib"))
sys.path.insert(0, HERE)
from comfy_client import Comfy  # noqa: E402
from lanes import path_recorder  # noqa: E402
import build_workflow as bw  # noqa: E402

FIXED = {"relayvsr_x2": 2, "relayvsr_x4": 4}  # factor is a property of the checkpoint


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


def score(out, gt):
    w, h = probe(gt)
    lavfi = "[0:v]scale=%d:%d:flags=area,format=rgb24[a];[1:v]format=rgb24[b];" % (w, h)
    r = {}
    for f, key, rx in (("psnr", "psnr", r"average:([\d.inf]+)"), ("ssim", "ssim", r"All:([\d.]+)")):
        p = subprocess.run(["ffmpeg", "-v", "info", "-i", out, "-i", gt, "-lavfi", lavfi + "[a][b]" + f,
                            "-f", "null", "-"], capture_output=True, text=True)
        m = re.search(rx, p.stderr)
        r[key] = float(m.group(1)) if m and m.group(1) != "inf" else None
    r["out_size"] = "%dx%d" % probe(out)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True)
    p.add_argument("--methods", required=True)
    p.add_argument("--factor", type=int, default=4)
    p.add_argument("--only", help="comma list of image names")
    p.add_argument("--json", help="results file (default: results.json next to this script). Output paths are recorded absolute if this path is absolute, else relative to the repo")
    p.add_argument("--tag", default="", help="label stored with each row (e.g. server)")
    p.add_argument("--cold", action="store_true", help="free models before each method's first image")
    a = p.parse_args()
    record = path_recorder(a.json)
    a.json = a.json or os.path.join(HERE, "results.json")

    c = Comfy()
    lr_dir = os.path.join(a.set, "lr%d" % a.factor)
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(lr_dir) if f.endswith(".png"))
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    rows = json.load(open(a.json)) if os.path.exists(a.json) else []
    for method in a.methods.split(","):
        if method in FIXED and FIXED[method] != a.factor:
            print("skip %s at x%d" % (method, a.factor))
            continue
        if a.cold:
            c.free()
        for i, n in enumerate(names):
            lr = os.path.join(lr_dir, n + ".png")
            w, h = probe(lr)
            up = c.upload(lr, subfolder="upscale_bench/lr%d" % a.factor)
            prefix = "upscale_bench/x%d/%s/%s" % (a.factor, method, n)
            wf = bw.build(method, up, factor=a.factor, width=w, height=h, prefix=prefix)
            r = c.run(wf)
            row = {"image": n, "method": method, "factor": a.factor, "in": "%dx%d" % (w, h),
                   "status": r["status"], "exec_s": r["exec_s"], "peak_vram_mib": r["peak_vram_mib"],
                   "first": i == 0, "tag": a.tag}
            if r["status"] == "success" and r["outputs"]:
                row["out"] = record(r["outputs"][0])
                row.update(score(r["outputs"][0], os.path.join(a.set, "gt", n + ".png")))
            else:
                row["error"] = r.get("error")
                print(r.get("traceback", "")[-1500:])
            rows = [x for x in rows if not (x["image"] == n and x["method"] == method
                                            and x["factor"] == a.factor)] + [row]
            json.dump(rows, open(a.json, "w"), indent=1)
            print("%-18s %-20s x%d %6s s  psnr %-6s ssim %-6s %s" % (
                method, n, a.factor, r["exec_s"], row.get("psnr"), row.get("ssim"), row.get("out_size", r["status"])),
                flush=True)


if __name__ == "__main__":
    main()
