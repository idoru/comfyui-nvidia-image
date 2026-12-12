#!/usr/bin/env python3
"""Per-frame spatial Pearson correlation between two grayscale videos (depth maps).

Decodes both to raw gray at a common small size and reports mean r across frames.
Used to test whether a structural control signal was actually followed.
Pure stdlib -- no numpy on this host.
"""
import subprocess, sys, math

W, H = 96, 72
N = W * H

def frames(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}",
                          "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    return [raw[i * N:(i + 1) * N] for i in range(len(raw) // N)]

def r_of(x, y):
    sx = sum(x); sy = sum(y)
    mx = sx / N; my = sy / N
    num = sxx = syy = 0.0
    for a, b in zip(x, y):
        da = a - mx; db = b - my
        num += da * db; sxx += da * da; syy += db * db
    d = math.sqrt(sxx * syy)
    return num / d if d > 0 else 0.0

ref = frames(sys.argv[1])
print(f"reference: {sys.argv[1].split('/')[-1]}  {len(ref)} frames")
for p in sys.argv[2:]:
    f = frames(p)
    rs = [r_of(ref[i], f[i]) for i in range(min(len(ref), len(f)))]
    if not rs:
        print(f"  (no frames) {p}"); continue
    m = sum(rs) / len(rs)
    print(f"  r={m:+.3f}  (min {min(rs):+.3f} max {max(rs):+.3f})  n={len(rs)}  {p.split('/')[-1]}")
