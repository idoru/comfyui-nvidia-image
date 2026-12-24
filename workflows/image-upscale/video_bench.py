#!/usr/bin/env python3
"""RelayVSR vs SeedVR2 (3B / 7B / 7B sharp) vs Kandinsky 6.0 VSR 2.0 video upscaling, x2 (Kandinsky
also x4: k6vsr_x4), on the same clips.

4K (3840x2160) from a 16:9 864x480 clip, two ways:
  k6vsr_4k            lanczos the clip to 960x540 first, then Kandinsky x4 (exactly 3840x2160)
  k6vsr_x4_lanczos4k  lanczos the k6vsr_x4 output (3456x1920) up to 3840x2160 (needs the k6vsr_x4 row);
                      its time is the x4 run's plus the resize
Both are scored against the original clip, like k6vsr_x4.

    LANE=1 \\
        python3 video_bench.py --clips a.mp4,b.mp4 [--methods ...] [--json out.json]

Scores (ffmpeg), as in ../relayvsr/bench.py:
  fidelity  PSNR of the upscale area-downscaled back to the source, vs the source
  flicker   mean frame-to-frame luma change of the upscale / that of a lanczos
            upscale of the same clip (1.00 = adds no temporal shimmer)
"""
import argparse
from fractions import Fraction
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "workflows", "lib"))
sys.path.insert(0, HERE)
import importlib.util  # noqa: E402
from comfy_client import Comfy  # noqa: E402
from lanes import path_recorder  # noqa: E402
import build_video_workflow as seed  # noqa: E402

# relayvsr's builder is also called build_workflow.py; load it by path
_spec = importlib.util.spec_from_file_location(
    "relayvsr_build", os.path.join(REPO, "workflows", "relayvsr", "build_workflow.py"))
relay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(relay)


def ff(args):
    return subprocess.run(["ffmpeg", "-v", "info", "-hide_banner"] + args + ["-f", "null", "-"],
                          capture_output=True, text=True).stderr


def size(p):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", p], capture_output=True, text=True).stdout.strip().split(",")
    return int(o[0]), int(o[1])


def flicker(p, w=None, h=None):
    vf = ("scale=%d:%d:flags=lanczos," % (w, h) if w else "") + \
         "format=gray,tblend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG"
    v = [float(x) for x in re.findall(r"YAVG=([\d.]+)", ff(["-i", p, "-vf", vf]))]
    return sum(v) / max(len(v), 1)


def fidelity(out, src):
    w, h = size(src)
    m = re.search(r"average:([\d.]+)", ff(["-i", out, "-i", src, "-lavfi",
                                           "[0:v]scale=%d:%d:flags=area[a];[a][1:v]psnr" % (w, h)]))
    return float(m.group(1)) if m else None


def lanczos4k(rows, name, clip, record, bases):
    """k6vsr_x4_lanczos4k: the existing k6vsr_x4 output resized to 3840x2160 (lanczos, x264 crf 10)."""
    x4 = next(x for x in rows if x["clip"] == name and x["method"] == "k6vsr_x4" and x["status"] == "success")
    src = x4["out"] if os.path.isabs(x4["out"]) else os.path.join(REPO, x4["out"])
    out = os.path.join(REPO, "output", "vbench", "k6vsr_x4_lanczos4k", name + ".mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t = time.time()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", "scale=3840:2160:flags=lanczos", "-c:v", "libx264",
                    "-crf", "10", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "copy", out], check=True)
    dt = time.time() - t
    if (3840, 2160) not in bases:
        bases[(3840, 2160)] = flicker(clip, 3840, 2160)
    return {"clip": name, "method": "k6vsr_x4_lanczos4k", "status": "success", "exec_s": round(x4["exec_s"] + dt, 3),
            "resize_s": round(dt, 1), "peak_vram_mib": x4["peak_vram_mib"], "out": record(out), "size": "3840x2160",
            "fidelity_db": fidelity(out, clip), "flicker": round(flicker(out) / bases[(3840, 2160)], 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", required=True)
    p.add_argument("--methods", default="relayvsr_x2,seedvr2_3b,seedvr2_7b,seedvr2_7b_sharp")
    p.add_argument("--json", help="results file (default: video_results.json next to this script). Output paths are recorded absolute if this path is absolute, else relative to the repo")
    a = p.parse_args()
    record = path_recorder(a.json)
    a.json = a.json or os.path.join(HERE, "video_results.json")
    c = Comfy()
    rows = json.load(open(a.json)) if os.path.exists(a.json) else []
    for clip in a.clips.split(","):
        name = os.path.splitext(os.path.basename(clip))[0]
        w, h = size(clip)
        fps = float(Fraction(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=r_frame_rate", "-of", "csv=p=0", clip],
                                  capture_output=True, text=True).stdout.strip()))
        bases = {}
        up = c.upload(clip, subfolder="vbench")
        for m in a.methods.split(","):
            prefix = "vbench/%s/%s" % (m, name)
            if m == "k6vsr_x4_lanczos4k":
                row = lanczos4k(rows, name, clip, record, bases)
                rows = [x for x in rows if not (x["clip"] == name and x["method"] == m)] + [row]
                json.dump(rows, open(a.json, "w"), indent=1)
                print("%s %-16s %-14s %7s s  fid %s  flicker %s" % (time.strftime("%H:%M:%S"), m, name, row["exec_s"],
                                                                    row["fidelity_db"], row["flicker"]), flush=True)
                continue
            if m == "relayvsr_x2":
                wf = relay.build(up, 2, fps=fps, filename_prefix=prefix)
            elif m == "k6vsr_4k":  # 16:9 clip -> 960x540 (lanczos) -> x4 = 3840x2160
                pre = os.path.join(REPO, "output", "vbench", "src", name + "_960x540.mp4")
                os.makedirs(os.path.dirname(pre), exist_ok=True)
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-vf", "scale=960:540:flags=lanczos",
                                "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", "-c:a", "copy", pre], check=True)
                wf = seed.k6vsr(c.upload(pre, subfolder="vbench"), "4x", prefix=prefix)
            elif m.startswith("k6vsr"):  # k6vsr_x2 / k6vsr_x2_nabla / k6vsr_x4
                wf = seed.k6vsr(up, "4x" if "_x4" in m else "2x", nabla=m.endswith("_nabla"), prefix=prefix)
            else:
                wf = seed.build(up, m.split("_", 1)[1], 2, prefix=prefix)
            r = c.run(wf)
            row = {"clip": name, "method": m, "status": r["status"], "exec_s": r["exec_s"],
                   "peak_vram_mib": r["peak_vram_mib"]}
            if r["status"] == "success":
                out = r["outputs"][0]
                ow, oh = size(out)
                if (ow, oh) not in bases:  # lanczos of the clip to the output size
                    bases[(ow, oh)] = flicker(clip, ow, oh)
                base = bases[(ow, oh)]
                row.update(out=record(out), size="%dx%d" % size(out), fidelity_db=fidelity(out, clip),
                           flicker=round(flicker(out) / base, 3))
            else:
                row["error"] = r.get("error")
            rows = [x for x in rows if not (x["clip"] == name and x["method"] == m)] + [row]
            json.dump(rows, open(a.json, "w"), indent=1)
            print("%s %-16s %-14s %7s s  %6s MiB  fid %s  flicker %s" % (
                time.strftime("%H:%M:%S"), m, name, r["exec_s"], r["peak_vram_mib"], row.get("fidelity_db"), row.get("flicker")), flush=True)


if __name__ == "__main__":
    main()
