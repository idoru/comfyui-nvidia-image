#!/usr/bin/env python3
"""Contact sheets for review: review.py OUTDIR [model,model...]. 16 x 10 pictures per sheet, in plan order, finished
ones only. Uses the site's thumbnails, so run gen_pfp.py first. Prints the ids of every row. List ids to render again
in a file for `render.py --redo`, or to leave out in rejects.txt."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render  # noqa: E402
from lanes import OUTPUT  # noqa: E402
from sheet import sheet  # noqa: E402

out, only = sys.argv[1], set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
os.makedirs(out, exist_ok=True)
tdir = os.path.join(OUTPUT, "newmodels-compare", "pfp", "t")
pics = [p for p in render.plan() if (not only or p["model"] in only) and os.path.exists(os.path.join(tdir, p["id"] + ".webp"))]
if only:
    pics.sort(key=lambda p: p["model"])  # stable: plan order within a model
ids = [p["id"] for p in pics]
th = [os.path.join(tdir, i + ".webp") for i in ids]
with ThreadPoolExecutor(6) as ex:
    list(ex.map(lambda n: sheet(os.path.join(out, "r%02d.jpg" % (n // 160)), 16, 110, th[n:n + 160]), range(0, len(th), 160)))
with open(os.path.join(out, "rows.txt"), "w") as f:
    for n in range(0, len(ids), 16):
        f.write("r%02d row %2d %s: %s\n" % (n // 160, n % 160 // 16 + 1, pics[n]["model"], " ".join(ids[n:n + 16])))
print(len(ids), "pictures,", -(-len(ids) // 160), "sheets")
