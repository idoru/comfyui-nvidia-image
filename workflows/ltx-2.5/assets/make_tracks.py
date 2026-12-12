#!/usr/bin/env python3
"""Generate `points_store` JSON for the Motion-Track IC-LoRA workflow.

The template expects tracks drawn by hand in the LTX Sparse Track Editor, which is
a browser widget. Headlessly we have to author the same JSON.

Format (from ComfyUI-LTXVideo/sparse_tracks.py): a list of splines, each a list of
`{"x": ..., "y": ...}` CONTROL points -- not per-frame positions. The node
re-interpolates them with a Catmull-Rom spline to exactly `points_to_sample`
points, so `points_to_sample` must equal the generated frame count and the number
of control points is free (1 = static, 2 = straight line, 3+ = curve).

Coordinates are in the pixel space of the image the editor is given -- i.e. the
still AFTER `ResizeImageMaskNode`, which for this workflow is the prepared asset's
own size (the resizes are no-ops by construction). Pass --width/--height to match.
"""
import argparse
import json
import math


def arc(w, h, x0, y0, x1, y1, bow=0.25, n=5):
    """Control points along a circular-ish arc bowed `bow` of its length."""
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / L, dx / L
    pts = []
    for i in range(n):
        t = i / (n - 1)
        b = math.sin(math.pi * t) * bow * L
        pts.append({"x": x0 + dx * t + nx * b, "y": y0 + dy * t + ny * b})
    return pts


def line(x0, y0, x1, y1, n=2):
    return [{"x": x0 + (x1 - x0) * i / (n - 1), "y": y0 + (y1 - y0) * i / (n - 1)}
            for i in range(n)]


def hold(x, y):
    return [{"x": x, "y": y}]


PRESETS = {
    # Each preset returns splines in NORMALISED [0,1] coordinates, scaled below,
    # so one preset works at any prepared resolution.
    "sweep_lr": lambda: [arc(1, 1, 0.08, 0.62, 0.92, 0.45, bow=0.18, n=5)],
    "sweep_rl": lambda: [arc(1, 1, 0.92, 0.45, 0.08, 0.62, bow=0.18, n=5)],
    "rise": lambda: [arc(1, 1, 0.5, 0.9, 0.55, 0.15, bow=0.12, n=5)],
    "orbit": lambda: [[{"x": 0.5 + 0.32 * math.cos(2 * math.pi * i / 8),
                        "y": 0.5 + 0.28 * math.sin(2 * math.pi * i / 8)}
                       for i in range(9)]],
    "push_in": lambda: [line(0.20, 0.30, 0.38, 0.40, 3),
                        line(0.80, 0.30, 0.62, 0.40, 3),
                        line(0.20, 0.75, 0.38, 0.62, 3),
                        line(0.80, 0.75, 0.62, 0.62, 3)],
    "two_apart": lambda: [line(0.45, 0.55, 0.12, 0.50, 3),
                          line(0.55, 0.55, 0.88, 0.50, 3)],
    "static": lambda: [hold(0.5, 0.5)],
}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("preset", choices=sorted(PRESETS))
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()

    splines = [[{"x": round(pt["x"] * a.width, 2), "y": round(pt["y"] * a.height, 2)}
                for pt in sp] for sp in PRESETS[a.preset]()]
    for sp in splines:
        for pt in sp:
            if not (0 <= pt["x"] <= a.width and 0 <= pt["y"] <= a.height):
                raise SystemExit("control point %s outside %dx%d"
                                 % (pt, a.width, a.height))
    js = json.dumps(splines)
    if a.out == "-":
        print(js)
    else:
        open(a.out, "w").write(js + "\n")
        print("%d spline(s), %d control points -> %s"
              % (len(splines), sum(len(s) for s in splines), a.out))


if __name__ == "__main__":
    main()
