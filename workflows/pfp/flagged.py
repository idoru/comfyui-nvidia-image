#!/usr/bin/env python3
"""Ids the inspector flags in the current pictures: wrong subject, lettering, or a known character or logo.
flagged.py > ids.txt, then `render.py --redo ids.txt` and `inspect_pics.py`; or > rejects.txt to drop them."""
import os
import render

res, ins = (render.read_results(os.path.join(render.OUT, f)) for f in ("results.jsonl", "inspect.jsonl"))
for p in render.plan():
    v = ins.get(p["id"])
    if v and v["seed"] == res[p["id"]]["seed"] and (v["match"] == "no" or v["text"] or v["known"]):
        print(p["id"])
