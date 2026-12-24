"""pfp.html: the profile-picture chooser (workflows/pfp). Called from gen_site.py (S = that module), or

    python3 gen_pfp.py        # only this page

Every picture becomes a 512 px JPG (the download; Slack takes JPG and PNG) and a 160 px WebP thumbnail,
without the plain margin some models paint around it.
The page itself is pfp.js, which reads pfp/data.json.
"""
import colorsys
import html
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

S = None
HERE = os.path.dirname(os.path.abspath(__file__))
HUES = [("red", 12), ("orange", 42), ("yellow", 68), ("green", 165), ("blue", 255), ("purple", 292), ("pink", 345), ("red", 361)]


def colour_name(rgb):
    h, l, s = colorsys.rgb_to_hls(*(x / 255 for x in rgb))
    if l < 0.16:
        return "black"
    if l > 0.9 or (l > 0.8 and s < 0.35):
        return "white"
    if s < 0.16:
        return "grey"
    if 12 < h * 360 < 45 and l < 0.42:
        return "brown"
    return next(n for n, top in HUES if h * 360 < top)


def border_colour(px, n=16):
    """The colour most of the picture's rim has: what it looks like in a channel list."""
    from collections import defaultdict
    b = defaultdict(list)
    for y in range(n):
        for x in range(n):
            if min(x, y, n - 1 - x, n - 1 - y) < 3:
                c = px[(y * n + x) * 3:(y * n + x) * 3 + 3]
                b[colour_name(c)].append(c)
    name, cs = max(b.items(), key=lambda kv: len(kv[1]))
    return name, "#%02x%02x%02x" % tuple(sum(c[i] for c in cs) // len(cs) for i in range(3))


def margin_crop(src, n=256):
    """Some models paint the picture as a smaller rectangle on a plain margin (Ideogram: on a fake transparency
    checkerboard). Returns the square inside it as (size, x, y) fractions, or None when there is no such margin."""
    b = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", src, "-vf", "scale=%d:%d:flags=area,format=rgb24" % (n, n),
                        "-frames:v", "1", "-f", "rawvideo", "-"], check=True, stdout=subprocess.PIPE).stdout
    rim = [(x, y) for i in range(n) for x, y in ((i, 1), (i, n - 2), (1, i), (n - 2, i))]
    at = lambda x, y: b[(y * n + x) * 3:(y * n + x) * 3 + 3]
    lo, hi = [], []  # the margin's colour range: a checkerboard has two greys
    for c in range(3):
        v = sorted(at(x, y)[c] for x, y in rim)
        lo.append(v[len(v) // 25])
        hi.append(v[-len(v) // 25])
    if max(q - p for p, q in zip(lo, hi)) > 48:
        return None
    tol = 10 if max(q - p for p, q in zip(lo, hi)) > 12 else 18
    off = lambda x, y: any(v < p - tol or v > q + tol for v, p, q in zip(at(x, y), lo, hi))
    if sum(off(x, y) for x, y in rim) > 0.02 * len(rim):
        return None
    rows = [sum(off(x, y) for x in range(n)) for y in range(n)]
    cols = [sum(off(x, y) for y in range(n)) for x in range(n)]
    ys, xs = [i for i, v in enumerate(rows) if v > 0.45 * n], [i for i, v in enumerate(cols) if v > 0.45 * n]
    if not ys or not xs:
        return None
    x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
    w, h = x1 - x0, y1 - y0
    grey = min(lo) > 150 and max(hi) < 225 and max(max(v) - min(v) for v in (lo, hi)) < 10  # the checkerboard
    # a frame has four straight, filled sides and nothing sticking out; a round badge or a figure has not
    sides = [rows[y0 + 3] / w, rows[y1 - 4] / w, cols[x0 + 3] / h, cols[x1 - 4] / h]
    out = sum(rows) - sum(off(x, y) for y in range(y0, y1) for x in range(x0, x1))
    if min(sides) < (0.7 if grey else 0.88) or not 0.85 < w / h < 1.18 or min(w, h) < 0.5 * n or out > 0.01 * n * n:
        return None
    side = min(w, h) * (0.94 if grey else 0.965)  # past rounded corners
    return side / n, (x0 + (w - side) / 2) / n, (y0 + (h - side) / 2) / n


def one(r):
    """Derivatives of one picture (skipped when fresh); returns (id, colour name, hex, spread)."""
    src = S.repo_path(r["out"])
    full, th, px = (os.path.join(S.SITE, "pfp", d, r["id"] + e) for d, e in (("512", ".jpg"), ("t", ".webp"), ("px", ".rgb")))
    if not (all(os.path.exists(p) for p in (full, th, px)) and os.path.getmtime(px) >= max(os.path.getmtime(src), os.path.getmtime(__file__))):
        c = margin_crop(src)
        crop = "crop=iw*%.4f:iw*%.4f:iw*%.4f:ih*%.4f," % (c[0], c[0], c[1], c[2]) if c else ""
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "1", "-i", src, "-filter_complex",
                        "[0:v]" + crop + "format=rgb24,split=3[a][b][c];[a]scale=512:512:flags=lanczos[A];"
                        "[b]scale=160:160:flags=lanczos[B];[c]scale=16:16:flags=area,format=rgb24[C]",
                        "-map", "[A]", "-q:v", "2", "-pix_fmt", "yuvj444p", "-frames:v", "1", full,
                        "-map", "[B]", "-c:v", "libwebp", "-quality", "82", "-frames:v", "1", th,
                        "-map", "[C]", "-f", "rawvideo", "-frames:v", "1", px], check=True)
    b = open(px, "rb").read()
    lum = [sum(b[i:i + 3]) / 3 for i in range(0, len(b), 3)]
    m = sum(lum) / len(lum)
    name, hx = border_colour(b)
    return r["id"], name, hx, (sum((x - m) ** 2 for x in lum) / len(lum)) ** 0.5


def build(site):
    global S
    S = site
    sys.path.insert(0, os.path.join(S.REPO, "workflows", "pfp"))
    import render
    from ideas import COLLECTIONS
    from styles import STYLES
    res = render.read_results(os.path.join(S.NM, "pfp", "results.jsonl"))
    drop_f = os.path.join(S.REPO, "workflows", "pfp", "rejects.txt")  # ids that failed review
    drop = set(open(drop_f).read().split()) if os.path.exists(drop_f) else set()
    pics = [p for p in render.plan() if res.get(p["id"], {}).get("status") == "success" and p["id"] not in drop]
    if not pics:
        return []
    for p in pics:  # a redone picture may come from another model than planned
        p["model"] = res[p["id"]]["model"]
    for d in ("512", "t", "px"):
        os.makedirs(os.path.join(S.SITE, "pfp", d), exist_ok=True)
    with ThreadPoolExecutor(12) as ex:
        info = {i: (n, h, sd) for i, n, h, sd in ex.map(one, [res[p["id"]] for p in pics])}
    flat = [i for i, v in info.items() if v[2] < 4]
    if flat:
        print("pfp: nearly blank, look at these:", " ".join(flat))
    models, styles = list(render.MODELS), list(STYLES)
    cids = [c[0] for c in COLLECTIONS]
    data = {"collections": [[c[0], c[1], c[2]] for c in COLLECTIONS], "models": [render.MODELS[m][0] for m in models],
            "styles": [[STYLES[s][0], STYLES[s][1]] for s in styles],
            # id, collection, subject, style, model, colour name, rim colour, prompt, version (cache buster for redone pictures)
            "pics": [[p["id"], cids.index(p["collection"]), p["subject"], styles.index(p["style"]), models.index(p["model"]),
                      info[p["id"]][0], info[p["id"]][1], res[p["id"]]["prompt"],
                      "%x" % (res[p["id"]]["seed"] % 65536)] for p in pics]}
    json.dump(data, open(os.path.join(S.SITE, "pfp", "data.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    for f in ("pfp.js", "pfp.css"):
        shutil.copy2(os.path.join(HERE, f), os.path.join(S.SITE, f))
    used = len({p["model"] for p in pics})
    n = "{:,}".format(len(pics))
    body = open(os.path.join(HERE, "pfp.html")).read().replace("{{N}}", n).replace("{{MODELS}}", str(used)) \
        .replace("{{STYLES}}", str(len({p["style"] for p in pics}))).replace("{{IDEAS}}", str(len({p["subject"] for p in pics})))
    S.page("Profile pics", body, "pfp.html", head_extra='<link rel="stylesheet" href="pfp.css">',
           tail='<script src="pfp.js" defer></script>')
    S.PFP_CARD = ("pfp.html", "Pick one", "Profile pics: %s avatars for Slack and friends" % n,
                  "<p>%s invented characters, each drawn four ways, in %s art styles by %s image models. Filter by mood, style or "
                  "colour, try one on in a mock channel, download at 512&times;512.</p>"
                  % (html.escape(str(len({p["subject"] for p in pics}))), len({p["style"] for p in pics}), used),
                  ["pfp/512/%s.jpg" % i for i in [p["id"] for p in pics][len(pics) // 9::len(pics) // 4][:4]])
    return ["pfp.html"]


if __name__ == "__main__":
    import gen_site
    print(build(gen_site))
