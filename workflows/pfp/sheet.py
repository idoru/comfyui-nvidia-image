#!/usr/bin/env python3
"""Contact sheet for review: sheet.py OUT.jpg COLS SIDE image... (any mix of formats)."""
import subprocess
import sys


def sheet(out, cols, side, files):
    rows = -(-len(files) // cols)
    f = "".join("[%d:v]scale=%d:%d,setsar=1,format=rgb24[v%d];" % (i, side, side, i) for i in range(len(files)))
    lay = "|".join("%d_%d" % (i % cols * side, i // cols * side) for i in range(len(files)))
    f += "".join("[v%d]" % i for i in range(len(files))) + "xstack=inputs=%d:layout=%s:fill=black" % (len(files), lay)
    subprocess.run(["ffmpeg", "-v", "error", "-y"] + [a for x in files for a in ("-i", x)]
                   + ["-filter_complex", f, "-frames:v", "1", "-q:v", "3", out], check=True)
    return rows


if __name__ == "__main__":
    sheet(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
