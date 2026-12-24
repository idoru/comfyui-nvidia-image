#!/usr/bin/env python3
"""Compare a rectangular region of two videos.

  region.py A.mp4 'crop=w:h:x:y' B.mp4 'crop=w:h:x:y' [downscale_w]

Reports per-frame Pearson r and PSNR over the region, in luma.  Pure stdlib.
Used to test outpaint/inpaint against ground truth: high r on a synthesised
region means the model rebuilt what was actually there.
"""
import subprocess, sys, math

def load(path, crop, w, h):
    vf = f"{crop},scale={w}:{h}"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", vf,
                          "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    n = w * h
    return [raw[i * n:(i + 1) * n] for i in range(len(raw) // n)]

def stats(x, y):
    n = len(x)
    mx = sum(x) / n; my = sum(y) / n
    num = sxx = syy = se = 0.0
    for a, b in zip(x, y):
        da = a - mx; db = b - my
        num += da * db; sxx += da * da; syy += db * db
        se += (a - b) ** 2
    d = math.sqrt(sxx * syy)
    mse = se / n
    psnr = 10 * math.log10(255.0 ** 2 / mse) if mse > 0 else 99.0
    return (num / d if d > 0 else 0.0), psnr

a, ca, b, cb = sys.argv[1:5]
W = int(sys.argv[5]) if len(sys.argv) > 5 else 128
H = 96
A = load(a, ca, W, H); B = load(b, cb, W, H)
n = min(len(A), len(B))
rs = []; ps = []
for i in range(n):
    r, p = stats(A[i], B[i]); rs.append(r); ps.append(p)
print(f"n={n}  r={sum(rs)/n:+.3f} (min {min(rs):+.3f})  psnr={sum(ps)/n:.2f} dB")
