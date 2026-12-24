#!/usr/bin/env python3
"""Have a vision-language model (Qwen3-VL 8B, on ComfyUI) look at every picture of the collection.

    python3 inspect_pics.py [--only ids.txt]   # resumes; a re-rendered picture (new seed) is inspected again
    python3 inspect_pics.py --report           # what it flagged
    python3 inspect_pics.py --work [--report]  # a separate question: nudity or gore, for a page people use at work

Results: <output>/newmodels/pfp/inspect.jsonl. The flags are a shortlist for a person to look at, not a verdict.
"""
import argparse
import collections
import json
import os
import re
import threading
import time

import render
from comfy_client import Comfy
from graph import G, L, finalize

PATH = os.path.join(render.OUT, "inspect.jsonl")
ASK = """You are checking a profile picture before it is published. It was meant to show: %s.
Look carefully, including the corners and edges, then answer with exactly these four lines and nothing else:
MATCH: yes, partly or no (is the main subject recognisably what was meant?)
TEXT: none, or copy any letters, words, signature, caption or watermark visible anywhere
KNOWN: none, or the name of a real brand logo or an existing famous character that it clearly copies
BROKEN: no, or a few words on an obvious defect (extra limb, malformed face or hand, cut-off head)"""

WORK = """Is this picture unsuitable as a profile picture at work, because a person in it is naked, topless, has no visible
clothing on the chest, wears only underwear or is posed sexually, or because it shows gore? Answer with one word: yes or no."""


def graph(r, subject, server, work=False):
    g = G()
    sub = "/".join(r["out"].split("/")[1:])  # output[-1]/pfp/<model>/<file> -> path inside that server's output
    clip = g.add("CLIPLoader", clip_name="qwen3vl_8b_int8_convrot.safetensors", type="qwen_image")
    t = g.add("TextGenerate", clip=L(clip), prompt=WORK if work else ASK % subject, image=L(g.add("LoadImage", image=sub + " [output]")),
              max_length=4 if work else 90, sampling_mode="off")
    g.add("PreviewAny", source=L(t))
    return finalize(g, server)


def parse(t):
    d = {k.lower(): v.strip() for k, v in re.findall(r"^\W*(MATCH|TEXT|KNOWN|BROKEN)\W*:\W*(.*)$", t, re.M)}
    none = ("none", "no", "n/a", "")
    clean = lambda k: "" if d.get(k, "").lower().strip(" .\"'*") in none else d.get(k, "")
    return {"match": d.get("match", "?").lower().split()[0].strip(".,*") if d.get("match") else "?",
            "text": clean("text"), "known": clean("known"), "broken": clean("broken")}


def lane_worker(n, todo, subjects, sink, work):
    c, live = Comfy(lane_no=n), {}
    c.free()
    while todo or live:
        while todo and len(live) < 4:
            r = todo.popleft()
            live[c._post("/prompt", {"prompt": graph(r, subjects[r["id"]], c.url, work), "client_id": c.client_id})["prompt_id"]] = r
        time.sleep(0.1)
        for pid in list(live):
            h = c._get("/history/" + pid).get(pid)
            if h:
                r = live.pop(pid)
                t = next((o["text"][0] for o in h["outputs"].values() if "text" in o), "")
                sink(dict({"work": t.strip().lower().strip(".")} if work else parse(t), id=r["id"], seed=r["seed"], raw=t))
    c.free()


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--only")
    a.add_argument("--limit", type=int)
    a.add_argument("--report", action="store_true")
    a.add_argument("--work", action="store_true", help="ask only whether the picture is unsuitable at work (inspect_work.jsonl)")
    a = a.parse_args()
    path = PATH.replace(".jsonl", "_work.jsonl") if a.work else PATH
    plan = {p["id"]: p for p in render.plan()}
    res, seen = render.read_results(os.path.join(render.OUT, "results.jsonl")), render.read_results(path)
    for k, r in res.items():
        if k in plan:
            plan[k]["model"] = r["model"]
    if a.report and a.work:
        print("\n".join(k for k, v in seen.items() if k in plan and v["seed"] == res[k]["seed"] and v["work"] != "no"))
        return
    if a.report:
        cur = [v for k, v in seen.items() if k in plan and v["seed"] == res[k]["seed"]]
        print(len(cur), "inspected;", collections.Counter(v["match"] for v in cur))
        for f in ("text", "known", "broken"):
            hit = [v for v in cur if v[f]]
            print("\n== %s: %d %s" % (f, len(hit), collections.Counter(plan[v["id"]]["model"] for v in hit).most_common()))
            for v in hit:
                print("  %-18s %-14s %s" % (v["id"], plan[v["id"]]["model"], v[f][:90]))
        hit = [v for v in cur if v["match"] == "no"]
        print("\n== match no:", len(hit), collections.Counter(plan[v["id"]]["model"] for v in hit).most_common())
        for v in hit:
            print("  %-18s %-14s %s" % (v["id"], plan[v["id"]]["model"], plan[v["id"]]["subject"]))
        return
    only = set(open(a.only).read().split()) if a.only else None
    todo = [r for k, r in res.items() if k in plan and r["status"] == "success" and (not only or k in only)
            and seen.get(k, {}).get("seed") != r["seed"]][:a.limit]
    f, lock, t0 = open(path, "a"), threading.Lock(), time.time()

    def sink(v):
        with lock:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
            f.flush()
    ts = []
    for n in (0, 1):  # a picture is inspected by the server whose output directory holds it
        out = os.path.basename(Comfy(lane_no=n).host_out.rstrip("/"))
        q = collections.deque(r for r in todo if r["out"].split("/")[0] == out)
        ts.append(threading.Thread(target=lane_worker, args=(n, q, {k: p["subject"] for k, p in plan.items()}, sink, a.work)))
    [t.start() for t in ts]
    [t.join() for t in ts]
    print("%d pictures in %.0f s" % (len(todo), time.time() - t0))


if __name__ == "__main__":
    main()
