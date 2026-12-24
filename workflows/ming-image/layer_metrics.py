#!/usr/bin/env python3
"""Ming Design-Layer decompositions -> web assets + metrics for ming.html.

Needs Pillow and numpy, so it runs inside the ComfyUI image (repo mounted at /r):

  docker run --rm --entrypoint /home/ubuntu/venv/bin/python -v $PWD:/r comfy-skcfi:sm120 \
      /r/workflows/ming-image/layer_metrics.py

For every successful layers/<version>/<case> job in output/newmodels/m048/layers.json:
  frames = [model composite, layer 1 (front) ... layer N (background)], all RGBA at the working size
  - each frame -> output/newmodels-compare/m048/layers/<version>_<case>_<i>.webp (lossy RGBA, q 88)
  - the job's input image, scaled exactly as the graph scales it (lanczos, centre crop) -> ..._input.webp
  - metrics: per-layer alpha coverage and bounding box; PSNR of the re-composite (layers N..1 alpha-over'd
    onto white, back to front) against the input; PSNR of the model's own composite frame against the input.
Writes output/newmodels/m048/layer_metrics.json.
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from lanes import REPO, OUTPUT, RESULTS  # noqa: E402

RES = os.path.join(RESULTS, "m048")
WEB = os.path.join(OUTPUT, "newmodels-compare", "m048", "layers")


def host_to_repo(p):
    """Result paths are absolute host paths; map them under the mounted repo."""
    i = p.find("/output")
    return os.path.join(REPO, p[i + 1:]) if i >= 0 else p


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def over_white(rgba):
    a = rgba[..., 3:4].astype(np.float64) / 255
    return rgba[..., :3] * a + 255 * (1 - a)


def main():
    layers = json.load(open(os.path.join(RES, "layers.json")))
    results = {}
    for f in os.listdir(RES):
        if f.endswith(".json") and f not in ("layer_metrics.json",):
            try:
                results.update(json.load(open(os.path.join(RES, f))))
            except (ValueError, AttributeError):
                pass
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    inp_dir = os.path.join(HERE, "assets", "fetched")
    os.makedirs(WEB, exist_ok=True)
    out = {}
    for key, v in layers.items():
        if v.get("status") != "success":
            continue
        ver, case = key.split("/")[1:]
        w, h = v["width"], v["height"]
        frames = sorted(host_to_repo(p) for p in v["outputs"])
        src = v.get("source")
        if src and "/" in src and src in results:  # a generated image: the job's first output
            src_path = host_to_repo(results[src]["outputs"][0])
        else:
            src_path = os.path.join(inp_dir, src or {"xmas": "ming_christmas_poster_input.png", "xmas3": "ming_christmas_poster_input.png",
                                                     "bbox": "ming_bbox_input.png", "rigging": "ming_rigging_input.png"}[case])
        inp = ImageOps.fit(Image.open(src_path).convert("RGB"), (w, h), Image.LANCZOS, centering=(0.5, 0.5))
        stem = "%s_%s" % (ver, case)
        inp.save(os.path.join(WEB, stem + "_input.webp"), quality=88)
        x = np.asarray(inp)
        ims = [np.asarray(Image.open(p).convert("RGBA")) for p in frames]
        info = []
        for i, (p, a) in enumerate(zip(frames, ims)):
            Image.fromarray(a).save(os.path.join(WEB, "%s_%d.webp" % (stem, i)), quality=88, method=5)
            al = a[..., 3] > 8
            ys, xs = np.nonzero(al)
            info.append({"file": os.path.basename(p), "coverage": float(al.mean()),
                         "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if xs.size else None})
        comp = np.full((h, w, 3), 255.0)
        for a in reversed(ims[1:]):  # background first
            al = a[..., 3:4].astype(np.float64) / 255
            comp = a[..., :3] * al + comp * (1 - al)
        comp8 = np.clip(comp + 0.5, 0, 255).astype(np.uint8)
        Image.fromarray(comp8).save(os.path.join(WEB, stem + "_recomposite.webp"), quality=88)
        out[key] = {"case": case, "version": ver, "width": w, "height": h, "n_layers": len(ims) - 1,
                    "frames": info, "psnr_recomposite": psnr(comp8, x),
                    "psnr_model_composite": psnr(over_white(ims[0]), x),
                    "exec_s": v["exec_s"], "peak_vram_mib": v["peak_vram_mib"], "spec": v.get("spec", ""),
                    "source": src}
        print("%-22s %2d layers  recomposite %.2f dB  model composite %.2f dB" % (key, len(ims) - 1, out[key]["psnr_recomposite"],
                                                                              out[key]["psnr_model_composite"]))
    json.dump(out, open(os.path.join(RES, "layer_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
