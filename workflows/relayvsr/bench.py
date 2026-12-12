#!/usr/bin/env python3
"""Upscale H3 / HyperFlow H3 Flash generations with RelayVSR and score them.

    python3 bench.py [--only SOURCE[,SOURCE]] [--methods relayvsr,esrgan,lanczos]

Sources are the HyperFlow bench's outputs listed in SOURCES, so run
../hyperflow-h3-flash/bench.py first (sources it has not made are skipped). For
every source clip three upscales are made at the same factor:

  relayvsr   RelayVSR xN (1 keyframe step + Flash decoder), audio passed through
  esrgan     RealESRGAN_x4plus per frame (resized to xN if N != 4), the classic baseline
  lanczos    ffmpeg lanczos -- the "just resize it" reference

and scored with ffmpeg:

  fidelity   PSNR / SSIM of the upscale, area-downscaled back to the source size,
             against the source. High = it added detail without moving structure.
  sharpness  mean ffmpeg blurdetect value (lower = sharper) at the output size.
  flicker    mean frame-to-frame luma difference (tblend) relative to lanczos;
             >1 means the upscaler adds temporal noise the source did not have.

x4 is used for sources up to 864x480 / 704x576; larger sources use x2 (x4 of
1344x768 would need ~25 GiB of host RAM for the decoded frames). ESRGAN is skipped
for x2 sources for the same reason (it can only run x4 and resize afterwards).
"""
import argparse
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
from comfy_client import Comfy  # noqa: E402
from lanes import RESULTS  # noqa: E402
import build_workflow as vsr  # noqa: E402

HF = os.path.join(RESULTS, "hyperflow")
SOURCES = [
    ("crosswalk_h3", "h3/crosswalk"), ("crosswalk_flash", "flash6/crosswalk"),
    ("fox_h3", "h3/fox"), ("fox_flash", "flash6/fox"),
    ("cafe_flash", "flash6/cafe"), ("wok_flash", "flash6/wok"),
    ("sarychev_flash", "flash6/i2v_sarychev"),
    ("hd_crosswalk_flash", "flash6/hd_crosswalk"), ("hd_fox_h3", "h3/hd_fox"),
]


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,nb_frames,r_frame_rate", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), int(s.get("nb_frames", 0)), float(num) / float(den)


def find(root, name):
    d = os.path.join(root, os.path.dirname(name))
    base = os.path.basename(name)
    if not os.path.isdir(d):
        return None
    hits = sorted(f for f in os.listdir(d) if f.startswith(base + "_") and f.endswith(".mp4"))
    return os.path.join(d, hits[-1]) if hits else None


def ff(*args):
    return subprocess.run(["ffmpeg", "-hide_banner", "-v", "info", "-y", *args],
                          capture_output=True, text=True)


def fidelity(up, src, w, h):
    p = ff("-i", up, "-i", src, "-lavfi", "[0:v]scale=%d:%d:flags=area[a];[a][1:v]psnr" % (w, h),
           "-f", "null", "-").stderr
    s = ff("-i", up, "-i", src, "-lavfi", "[0:v]scale=%d:%d:flags=area[a];[a][1:v]ssim" % (w, h),
           "-f", "null", "-").stderr
    psnr = re.findall(r"average:([0-9.]+|inf)", p)
    ssim = re.findall(r"All:([0-9.]+)", s)
    return (float(psnr[-1]) if psnr else None), (float(ssim[-1]) if ssim else None)


def sharpness(path):
    e = ff("-i", path, "-vf", "blurdetect=block_width=32:block_height=32", "-f", "null", "-").stderr
    m = re.findall(r"blur mean: ([0-9.]+)", e)
    return float(m[-1]) if m else None


def flicker(path):
    e = ff("-i", path, "-vf", "format=gray,tblend=all_mode=difference,signalstats,"
           "metadata=print:key=lavfi.signalstats.YAVG", "-f", "null", "-").stderr
    vals = [float(v) for v in re.findall(r"YAVG=([0-9.]+)", e)]
    return sum(vals) / len(vals) if vals else None


def esrgan_wf(video, factor, w, h, prefix):
    wf = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": video}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "RealESRGAN_x4plus.pth"}},
        "4": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["3", 0], "image": ["2", 0]}},
        "6": {"class_type": "CreateVideo", "inputs": {"images": ["4", 0], "audio": ["2", 1], "fps": 24}},
        "7": {"class_type": "SaveVideo", "inputs": {"video": ["6", 0], "filename_prefix": prefix,
                                                    "format": "auto", "codec": "auto"}},
    }
    if factor != 4:
        wf["5"] = {"class_type": "ImageScale", "inputs": {"image": ["4", 0], "upscale_method": "area",
                                                         "width": w * factor, "height": h * factor,
                                                         "crop": "disabled"}}
        wf["6"]["inputs"]["images"] = ["5", 0]
    return wf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma list of source ids")
    ap.add_argument("--methods", default="relayvsr,esrgan,lanczos")
    ap.add_argument("--out", default=os.path.join(RESULTS, "relayvsr"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    resf = os.path.join(a.out, "results.json")
    results = json.load(open(resf)) if os.path.exists(resf) else {}
    c = Comfy()
    methods = a.methods.split(",")
    for sid, rel in SOURCES:
        if a.only and sid not in a.only.split(","):
            continue
        src = find(HF, rel)
        if not src:
            print("skip %s: no source for %s" % (sid, rel))
            continue
        w, h, n, fps = probe(src)
        factor = 4 if w * h <= 864 * 576 else 2
        name = c.upload(src)
        results.setdefault(sid, {"src": src, "w": w, "h": h, "frames": n, "factor": factor})
        for m in methods:
            if m in results[sid]:
                continue
            prefix = "newmodels/relayvsr/%s/%s_x%d" % (m, sid, factor)
            if m == "relayvsr":
                cold = "_cold_x%d" % factor not in results
                if cold:
                    c.free()
                r = c.run(vsr.build(name, factor=factor, fps=fps, filename_prefix=prefix))
                if cold:
                    results["_cold_x%d" % factor] = {k: r[k] for k in ("exec_s", "peak_vram_mib")}
                    # rerun warm (decode etc. is not cached: the save prefix differs, but
                    # sampling would be -- so bump the seed)
                    r = c.run(vsr.build(name, factor=factor, fps=fps, seed=1, filename_prefix=prefix))
            elif m == "esrgan" and factor != 4:
                # RealESRGAN_x4plus at x4 of a 1344x768 clip is 5376x3072x124 float frames
                # (~24 GiB) before the area resize -- this OOM'd the 31 GiB host. Skip.
                print("skip %s esrgan: x4-then-resize does not fit host RAM at x%d" % (sid, factor))
                continue
            elif m == "esrgan":
                r = c.run(esrgan_wf(name, factor, w, h, prefix))
            else:
                outp = os.path.join(a.out, "lanczos", "%s_x%d.mp4" % (sid, factor))
                os.makedirs(os.path.dirname(outp), exist_ok=True)
                t0 = time.time()
                ff("-i", src, "-vf", "scale=%d:%d:flags=lanczos" % (w * factor, h * factor),
                   "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p",
                   "-c:a", "copy", outp)
                r = {"status": "success", "exec_s": round(time.time() - t0, 2), "outputs": [outp]}
            if r["status"] != "success":
                print("FAIL", sid, m, r.get("error"), r.get("traceback", "")[-1500:])
                results[sid][m] = r
                json.dump(results, open(resf, "w"), indent=1)
                continue
            outp = [o for o in r["outputs"] if o.endswith(".mp4")][0]
            ps, ss = fidelity(outp, src, w, h)
            r.update(out=outp, psnr=ps, ssim=ss, blur=sharpness(outp), flicker=flicker(outp))
            results[sid][m] = r
            json.dump(results, open(resf, "w"), indent=1)
            print("%-20s %-8s x%d exec=%ss peak=%s psnr=%s ssim=%s blur=%s flick=%s" % (
                sid, m, factor, r.get("exec_s"), r.get("peak_vram_mib"), ps, ss,
                r["blur"], r["flicker"]), flush=True)
        if "src_stats" not in results[sid]:
            results[sid]["src_stats"] = {"blur": sharpness(src), "flicker": flicker(src)}
            json.dump(results, open(resf, "w"), indent=1)


if __name__ == "__main__":
    main()
