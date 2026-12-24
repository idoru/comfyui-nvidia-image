#!/usr/bin/env python3
"""r2v control-efficacy check: did the reference image actually reach the output?

    ./palette_match.py <reference-image> <video> [<video> ...]

Builds a normalised 6x6x6 RGB histogram for the reference and for each video (mean
over all frames, decoded small), and reports the cosine similarity between them.

WHAT THIS DOES AND DOES NOT SHOW. A colour histogram is a signature, not identity:
a high score says the output carries the reference's palette, not that the subject
is recognisably the same object. It is a *comparative* instrument. Run it on the
reference-attached clip and on a baseline generated from the same prompt and seed
with the references detached; the gap between the two is the measurement. A single
number on its own is meaningless, because a prompt can name colours too -- which is
exactly why the ratified r2v prompt names none.

Pure stdlib: this host has no numpy.
"""
import subprocess
import sys
import math

W, H = 64, 64        # decode size; big enough for palette, small enough to be free
BINS = 6             # per channel -> 216 bins
FRAME = W * H * 3


def _raw(path, still):
    cmd = ["ffmpeg", "-v", "error", "-i", path,
           "-vf", f"scale={W}:{H}:flags=lanczos", "-pix_fmt", "rgb24",
           "-f", "rawvideo", "-"]
    if still:
        cmd[5:5] = ["-frames:v", "1"]   # after "-i <path>", not before it
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0 or len(out.stdout) < FRAME:
        sys.exit(f"cannot decode {path}: {out.stderr.decode()[:400]}")
    return out.stdout


def hist(path, still=False):
    raw = _raw(path, still)
    n = len(raw) // FRAME
    h = [0.0] * (BINS ** 3)
    step = 256 / BINS
    for f in range(n):
        base = f * FRAME
        for i in range(base, base + FRAME, 3):
            r = int(raw[i] / step)
            g = int(raw[i + 1] / step)
            b = int(raw[i + 2] / step)
            h[(r * BINS + g) * BINS + b] += 1
    tot = sum(h)
    return [x / tot for x in h], n


def cosine(a, b):
    num = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return num / (na * nb) if na and nb else 0.0


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: palette_match.py <reference-image> <video> [<video> ...]")
    ref, _ = hist(sys.argv[1], still=True)
    print(f"reference: {sys.argv[1]}")
    for v in sys.argv[2:]:
        h, n = hist(v)
        print(f"  {cosine(ref, h):.4f}  {v}  ({n} frames)")


if __name__ == "__main__":
    main()
