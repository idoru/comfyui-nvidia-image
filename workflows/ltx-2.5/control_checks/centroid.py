#!/usr/bin/env python3
"""Motion-centroid tracking test.

For each frame, take |frame(t) - frame(t-1)|, and compute the intensity-weighted
centroid of that difference image -- i.e. "where in the frame is the motion".
Then correlate that trajectory against the drawn track's own trajectory.

  centroid.py tracks.json W H video.mp4 [video.mp4 ...]

Pure stdlib.
"""
import subprocess, sys, json, math

W, H = 64, 36
N = W * H

def diff_centroids(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path,
                          "-vf", f"tblend=all_mode=difference,scale={W}:{H}",
                          "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    out = []
    for i in range(len(raw) // N):
        fr = raw[i * N:(i + 1) * N]
        s = sum(fr)
        if s == 0:
            out.append(None); continue
        sx = sy = 0
        for j, v in enumerate(fr):
            sx += v * (j % W); sy += v * (j // W)
        out.append((sx / s / W, sy / s / H))
    return out

def track_path(tj, n, iw, ih):
    """Catmull-Rom resample of the control points to n samples, normalised."""
    pts = [(p["x"] / iw, p["y"] / ih) for p in json.load(open(tj))[0]]
    if len(pts) == 1:
        return [pts[0]] * n
    ext = [pts[0]] + pts + [pts[-1]]
    segs = len(pts) - 1
    out = []
    for i in range(n):
        u = i / (n - 1) * segs
        s = min(int(u), segs - 1); t = u - s
        p0, p1, p2, p3 = ext[s], ext[s + 1], ext[s + 2], ext[s + 3]
        def cr(a, b, c, d):
            return 0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t
                          + (-a + 3 * b - 3 * c + d) * t ** 3)
        out.append((cr(p0[0], p1[0], p2[0], p3[0]), cr(p0[1], p1[1], p2[1], p3[1])))
    return out

def pear(x, y):
    n = len(x); mx = sum(x) / n; my = sum(y) / n
    num = sxx = syy = 0.0
    for a, b in zip(x, y):
        da = a - mx; db = b - my
        num += da * db; sxx += da * da; syy += db * db
    d = math.sqrt(sxx * syy)
    return num / d if d > 0 else 0.0

tj, iw, ih = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for v in sys.argv[4:]:
    c = diff_centroids(v)
    n = len(c)
    tr = track_path(tj, n + 1, iw, ih)[1:]
    xs = [(a[0], b[0]) for a, b in zip(c, tr) if a]
    ys = [(a[1], b[1]) for a, b in zip(c, tr) if a]
    rx = pear([a for a, _ in xs], [b for _, b in xs])
    ry = pear([a for a, _ in ys], [b for _, b in ys])
    print(f"  motion-centroid vs track:  r_x={rx:+.3f}  r_y={ry:+.3f}   n={len(xs)}  {v.split('/')[-1]}")
