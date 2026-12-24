#!/usr/bin/env python3
"""Generate the static comparison site from the bench and suite results.

    python3 workflows/compare-site/gen_site.py [notes.json]

Writes <output>/newmodels-compare/ (COMPARE_SITE_DIR overrides); serve it with any
static web server, e.g. `python3 -m http.server -d output/newmodels-compare`.

Inputs: <output>/newmodels/{h3prec,hyperflow,pih3,regen2k,ph3,h3img,relayvsr,upscale,longcat,3d}/results*.json
and m048/*.json (workflows/run.py), the prose in notes.json next to this file, and, if
present, two earlier static studies <output>/{klein3,sol-h3}-compare/, folded in as
klein3.html / solh3.html. hyperflow and ph3 results are required; every other page is
made only when its results exist. site.css + site.js (the full-size viewer) are copied
next to the pages. Media copies and JPEG previews are only made when missing, so
re-running is cheap.
"""
import glob
import html
import json
import os
import re
import shutil
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from lanes import REPO, OUTPUT, RESULTS, lane, repo_path  # noqa: E402

NM = RESULTS
SITE = os.environ.get("COMPARE_SITE_DIR") or os.path.join(OUTPUT, "newmodels-compare")
NOTES = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "notes.json")))
NAV = [("index.html", "Overview"),
       ("ph3.html", "Image models: P-H3 / H3-Image / Klein / Z-Image / Krea-2"),
       ("klein3.html", "FLUX.3 Klein precisions"),
       ("h3prec.html", "H3: original bf16 vs pruned / int8"),
       ("hyperflow.html", "HyperFlow H3 Flash vs H3"),
       ("pih3.html", "pi-H3 (2–4 steps) vs H3"),
       ("solh3.html", "Sol-H3 on MiniMax-H3"),
       ("regen2k.html", "Open-H3-Regenerate-2K"),
       ("relayvsr.html", "RelayVSR"),
       ("upscale.html", "Image + video upscaling"),
       ("longcat.html", "LongCat talking avatar"),
       ("3d.html", "3D generation"),
       ("ideogram46.html", "Ideogram 4.6"),
       ("ming.html", "Ming-Image design + layers"),
       ("birefnet.html", "BiRefNet-v2 background removal"),
       ("pan2.html", "PAN2 / FastPAN2"),
       ("wananimate2.html", "Wan-Animate-2"),
       ("tatami.html", "Comfy Tatami PBR materials"),
       ("pfp.html", "Profile pics")]

CSS = """
:root { --bg:#f6f6f4; --card:#fff; --ink:#1b1b1b; --mute:#666; --line:#ddd; --good:#1a7f37; --bad:#b42318; --accent:#2f5bd3; }
@media (prefers-color-scheme: dark) { :root { --bg:#121314; --card:#1c1d1f; --ink:#e8e8e6; --mute:#9a9a96; --line:#333; --good:#4ac26b; --bad:#ff7b72; --accent:#7aa2ff; } }
* { box-sizing:border-box }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.45 system-ui,sans-serif; }
main { max-width:1600px; margin:0 auto; padding:24px 16px 64px; }
h1 { margin:0 0 4px; font-size:24px }
.lede { color:var(--mute); margin:0 0 20px; max-width:980px }
section { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin:0 0 24px; }
h2 { margin:0 0 8px; font-size:19px } h2 code, h3 code { font-size:12px; color:var(--mute) }
h3 { margin:0 0 4px; font-size:15px } h3.steps { margin:14px 0 6px; font-size:13px; color:var(--mute); text-transform:uppercase; letter-spacing:.04em } .sub { margin:0 0 8px; color:var(--mute); font-size:12px }
details pre { white-space:pre-wrap; font-size:13px; background:var(--bg); padding:10px; border-radius:6px }
.grid { display:grid; grid-template-columns:repeat(var(--cols,3),minmax(0,1fr)); gap:12px }
@media (max-width:900px) { .grid { grid-template-columns:1fr } }
video, .grid img { width:100%; height:auto; border-radius:6px; background:#000; display:block }
.clip ul { list-style:none; padding:0; margin:6px 0 0; font-size:13px }
table.summary { border-collapse:collapse; margin:0 0 24px; background:var(--card); font-size:14px }
.summary th, .summary td { border:1px solid var(--line); padding:6px 12px; text-align:left }
.summary td.n { text-align:right; font-variant-numeric:tabular-nums }
.summary tr.grp th { background:var(--bg); color:var(--mute); font-weight:600 }
.grid.auto { grid-template-columns:repeat(auto-fill,minmax(230px,1fr)) }
.cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(440px,1fr)); gap:16px; margin:0 0 24px }
@media (max-width:520px) { .cards { grid-template-columns:1fr } }
.cards section { margin:0; display:flex; flex-direction:column; gap:8px }
.cards section p { margin:0 }
.cards .kind { font-size:12px; color:var(--mute); text-transform:uppercase; letter-spacing:.06em }
.cards .thumbs { display:grid; grid-template-columns:repeat(4,1fr); gap:6px; margin-top:auto }
.cards .thumbs img { width:100%; aspect-ratio:1; object-fit:cover; border-radius:5px; display:block; background:var(--line) }
.cards .go { font-weight:600 }
.good { color:var(--good) } .bad { color:var(--bad) } .mute { color:var(--mute) }
.verdict { border-left:4px solid var(--accent); padding:4px 12px; margin:12px 0; max-width:980px }
.wrap { overflow-x:auto }
"""



PFP_CARD = None  # set by gen_pfp.py, which builds the profile-pics page

def nav(path):
    return '<nav class="site">%s</nav>' % "".join(
        '<a href="%s"%s>%s</a>' % (h, ' aria-current="page"' if h == path else "", html.escape(t)) for h, t in NAV)


def page(title, body, path, css=CSS, head_extra="", tail=""):
    open(os.path.join(SITE, path), "w").write(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<title>%s</title><style>%s</style>%s<link rel=\"stylesheet\" href=\"site.css\"></head>"
        "<body><main>%s%s</main>%s<script src=\"site.js\" defer></script></body></html>\n"
        % (html.escape(title), css, head_extra, nav(path), body, tail))


def assets():
    for f in ("site.css", "site.js"):
        shutil.copy2(os.path.join(HERE, f), os.path.join(SITE, f))


def ffmpeg(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)


def link(src, dst_rel):
    src = repo_path(src)  # results may record paths relative to the repo
    dst = os.path.join(SITE, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):  # re-rendered outputs replace stale copies
        shutil.copy2(src, dst)
    return dst_rel


def web_jpg(src, dst_rel, max_side=1600, q=3):
    src = repo_path(src)
    dst = os.path.join(SITE, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
        ffmpeg("-i", src, "-vf", "scale='if(gt(iw,ih),min(%d,iw),-2)':'if(gt(iw,ih),-2,min(%d,ih))':flags=lanczos"
               % (max_side, max_side), "-q:v", str(q), dst)
    return dst_rel


def gib(mib):
    return "%.1f GiB" % (mib / 1024.0) if mib else "?"


def fmt_s(s):
    return "%.1f s" % s if s is not None else "?"


def note(key):
    return NOTES.get(key, "")


# ---------------------------------------------------------------- h3 precision
H3P_RES = os.path.join(NM, "h3prec", "results.json")
# (config, source, name, sub). "h3" is the ratified pruned int8_convrot run from
# the hyperflow bench (same prompts, sizes, seed), reused rather than re-rendered.
H3P_CFG = [("h3_bf16", "h3prec", "Original · bf16", "unpruned 33B release weights · 61.7 GiB"),
           ("h3_int8", "h3prec", "Original · int8_convrot", "unpruned 33B · 31.7 GiB"),
           ("h3_pruned_bf16", "h3prec", "Pruned · bf16", "20B · 37.5 GiB"),
           ("h3", "hyperflow", "Pruned · int8_convrot", "20B · 19.5 GiB · ratified default")]


def h3_original():
    """Successful original-bf16 runs (+ its cold run), for the other H3 pages."""
    if not os.path.exists(H3P_RES):
        return {}
    return {k: v for k, v in json.load(open(H3P_RES)).items()
            if k.startswith("h3_bf16/") and v.get("status") == "success"}


def psnr(test, ref):
    """Mean per-frame PSNR (all planes) of one video against another, in dB."""
    out = subprocess.run(["ffmpeg", "-v", "info", "-i", test, "-i", ref, "-lavfi", "[0:v][1:v]psnr",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.search(r"PSNR .*average:([0-9.]+|inf)", out)
    return float(m.group(1)) if m and m.group(1) != "inf" else None


def h3prec():
    import importlib.util
    spec = importlib.util.spec_from_file_location("h3pb", os.path.join(REPO, "workflows", "minimax-h3", "bench_precision.py"))
    h3pb = importlib.util.module_from_spec(spec); spec.loader.exec_module(h3pb)
    src = {"h3prec": json.load(open(H3P_RES)),
           "hyperflow": json.load(open(os.path.join(NM, "hyperflow", "results.json")))}
    where = {c[0]: c[1] for c in H3P_CFG}
    steps_f = os.path.join(NM, "h3prec", "results_steps.json")  # bench_precision.py --steps 40,50, all four checkpoints
    steps_res = json.load(open(steps_f)) if os.path.exists(steps_f) else {}
    STEPS = sorted({v["steps"] for v in steps_res.values() if v.get("status") == "success" and "config" in v})
    lc_f = os.path.join(NM, "h3prec", "results_liteca.json")  # bench_precision.py --steps 40,50 --liteca
    lc_res = json.load(open(lc_f)) if os.path.exists(lc_f) else {}
    LC_STEPS = sorted({v["steps"] for v in lc_res.values() if v.get("status") == "success" and "config" in v})

    def get_lc(cfg, sid, steps):
        v = lc_res.get("%s/%s@%d" % (cfg, sid, steps))
        return v if v and v.get("status") == "success" else None

    def get(cfg, sid, steps=20):
        v = steps_res.get("%s/%s@%d" % (cfg, sid, steps)) if steps != 20 else src[where[cfg]].get("%s/%s" % (cfg, sid))
        return v if v and v.get("status") == "success" else None

    cache_f = os.path.join(NM, "h3prec", "psnr.json")
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    dist = {}
    for s in h3pb.SCENES:
        ref = get("h3_bf16", s[0])
        for cfg, _, _, _ in H3P_CFG[1:]:
            v = get(cfg, s[0])
            if not (ref and v):
                continue
            key = "%s/%s" % (cfg, s[0])
            if key not in cache:
                cache[key] = psnr(v["outputs"][0], ref["outputs"][0])
            dist[key] = cache[key]
        for n in STEPS:  # at more steps, against the original bf16 at the same step count
            ref = get("h3_bf16", s[0], n)
            for cfg, _, _, _ in H3P_CFG[1:]:
                v = get(cfg, s[0], n)
                key = "%s/%s@%d" % (cfg, s[0], n)
                if ref and v:
                    if key not in cache:
                        cache[key] = psnr(v["outputs"][0], ref["outputs"][0])
                    dist[key] = cache[key]
        for n in LC_STEPS:  # LiteCa against the same checkpoint's full computation at the same step count
            for cfg, _, _, _ in H3P_CFG:
                v, ref = get_lc(cfg, s[0], n), get(cfg, s[0], n)
                key = "%s/%s@%dlc" % (cfg, s[0], n)
                if ref and v:
                    if key not in cache:
                        cache[key] = psnr(v["outputs"][0], ref["outputs"][0])
                    dist[key] = cache[key]
            for cfg, _, _, _ in H3P_CFG:  # and plain 20 steps against the same full run, for scale
                v, ref = get(cfg, s[0]), get(cfg, s[0], n)
                key = "%s/%s@20v%d" % (cfg, s[0], n)
                if ref and v:
                    if key not in cache:
                        cache[key] = psnr(v["outputs"][0], ref["outputs"][0])
                    dist[key] = cache[key]
    json.dump(cache, open(cache_f, "w"), indent=1)

    groups, peak, pgroups = {}, {}, {}
    for cfg, _, _, _ in H3P_CFG:
        for s in h3pb.SCENES:
            v = get(cfg, s[0])
            if not v:
                continue
            res = scene_group(s[0])
            groups.setdefault((cfg, res), []).append(v["exec_s"])
            peak[cfg] = max(peak.get(cfg, 0), v["peak_vram_mib"])
            if res != "style" and dist.get("%s/%s" % (cfg, s[0])) is not None:
                pgroups.setdefault(cfg, []).append(dist["%s/%s" % (cfg, s[0])])
    m = {k: st.mean(v) for k, v in groups.items()}

    rows = []
    for cfg, s_, name, sub in H3P_CFG:
        def cell(res):
            if (cfg, res) not in m or ("h3_bf16", res) not in m:
                return '<td class="n mute">—</td><td class="mute">—</td>'
            x = m[(cfg, res)]
            if cfg == "h3_bf16":
                return '<td class="n">%.1f s</td><td class="mute">baseline</td>' % x
            sp = m[("h3_bf16", res)] / x
            return '<td class="n">%.1f s</td><td class="%s">%.2f×</td>' % (x, "good" if sp >= 1 else "bad", sp)
        cold = src[s_].get("%s/_cold" % cfg, {}).get("exec_s")
        if cold is None:
            continue
        pv = pgroups.get(cfg)
        ptxt = "reference" if cfg == "h3_bf16" else ("%.1f dB" % st.mean(pv) if pv else "—")
        rows.append("<tr><th>%s<br><span class=\"sub\">%s</span></th>%s%s%s<td class=\"n\">%s</td><td class=\"n\">%s</td><td class=\"n\">%s</td></tr>"
                    % (name, sub, cell("t2v"), cell("img"), cell("hd"), fmt_s(cold), gib(peak.get(cfg)), ptxt))
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>checkpoint</th><th colspan="2">text → video<br>864×480 · 7 prompts</th>'
             '<th colspan="2">image → video / FLF2V<br>704×576 · 2 runs</th><th colspan="2">text → video<br>1344×768 · 3 prompts</th>'
             '<th>first run<br>(cold, model load)</th><th>peak VRAM<br>(whole GPU)</th><th>PSNR vs original<br>(mean over clips)</th>'
             '</tr></thead><tbody>%s</tbody></table></div>' % "".join(rows))

    steps_table = ""
    if STEPS:
        def mean_of(cfg, n, what):
            xs = []
            for s in h3pb.SCENES:
                if scene_group(s[0]) != "t2v":
                    continue
                v, key = get(cfg, s[0], n), "%s/%s" % (cfg, s[0]) + ("@%d" % n if n != 20 else "")
                if what == "time" and v:
                    xs.append(v["exec_s"])
                elif what == "psnr" and dist.get(key) is not None:
                    xs.append(dist[key])
            return st.mean(xs) if xs else None
        srows = []
        for cfg, _, name, sub in H3P_CFG:
            cells = []
            for n in [20] + STEPS:
                t, p = mean_of(cfg, n, "time"), mean_of(cfg, n, "psnr")
                cells.append('<td class="n">%s</td><td class="n">%s</td>' % (
                    "%.1f s" % t if t else "—", "reference" if cfg == "h3_bf16" else ("%.1f dB" % p if p else "—")))
            srows.append("<tr><th>%s</th>%s</tr>" % (name, "".join(cells)))
        steps_table = ('<h2 id="steps">20 vs %s sampling steps</h2><p class="sub">Text &rarr; video at 864&times;480, the seven '
                       'prompts, warm runs. PSNR is against the original bf16 at the same step count. Every clip below has '
                       'rows for each step count.</p>%s'
                       '<div class="wrap"><table class="summary"><thead><tr><th>checkpoint</th>%s</tr></thead><tbody>%s</tbody></table></div>'
                       % (" and ".join(map(str, STEPS)), note("h3p:steps") and '<p class="verdict">%s</p>' % note("h3p:steps"),
                          "".join('<th colspan="2">%d steps<br>time · PSNR</th>' % n for n in [20] + STEPS), "".join(srows)))

    lc_table = ""
    if LC_STEPS:
        def lc_mean(xs):
            xs = [x for x in xs if x is not None]
            return st.mean(xs) if xs else None
        t2v = [s[0] for s in h3pb.SCENES if scene_group(s[0]) == "t2v"]
        lrows = []
        for cfg, _, name, sub in H3P_CFG:
            cells = []
            for n in LC_STEPS:
                pairs = [(get(cfg, sid, n), get_lc(cfg, sid, n)) for sid in t2v]
                pairs = [(f, c) for f, c in pairs if f and c]
                if not pairs:
                    cells.append('<td class="n mute">—</td>' * 4)
                    continue
                full, lc = st.mean(f["exec_s"] for f, _ in pairs), st.mean(c["exec_s"] for _, c in pairs)
                p = lc_mean(dist.get("%s/%s@%dlc" % (cfg, sid, n)) for sid in t2v)
                cells.append('<td class="n">%.1f s</td><td class="n">%.1f s</td><td class="good">%.2f×</td><td class="n">%s</td>'
                             % (full, lc, full / lc, "%.1f dB" % p if p else "—"))
            p20 = lc_mean(dist.get("%s/%s@20v%d" % (cfg, sid, LC_STEPS[-1])) for sid in t2v)
            t20 = lc_mean(get(cfg, sid)["exec_s"] if get(cfg, sid) else None for sid in t2v)
            pk = max([v["peak_vram_mib"] for sid in t2v for v in [get_lc(cfg, sid, n) for n in LC_STEPS] if v] or [0])
            pf = max([v["peak_vram_mib"] for sid in t2v for v in [get(cfg, sid, n) for n in LC_STEPS] if v] or [0])
            lrows.append("<tr><th>%s</th>%s<td class=\"n\">%s</td><td class=\"n\">%s</td><td class=\"n\">%s → %s</td></tr>"
                         % (name, "".join(cells), "%.1f s" % t20 if t20 else "—", "%.1f dB" % p20 if p20 else "—",
                            gib(pf) if pf else "—", gib(pk) if pk else "—"))
        lc_table = ('<h2 id="liteca">LiteCa feature caching at %s steps</h2><p class="sub">'
                    '<a href="https://arxiv.org/abs/2612.06318">LiteCa</a> (training-free, ICLR 2027) with the paper\'s MiniMax-H3 '
                    'setting: steps 0&ndash;7 and every fifth step after are computed in full, the others are forecast from those '
                    'anchors (rank-3 gate basis, first-order Taylor, test-time correction): 14 of 40 and 16 of 50 steps run the '
                    'transformer. Ported to ComfyUI\'s native H3 in <code>nodes/liteca_h3</code>. Text &rarr; video at 864&times;480, '
                    'the seven prompts, warm runs; PSNR is each LiteCa clip against the <i>same checkpoint</i> computed in full at the '
                    'same step count, and the last PSNR column is plain 20 steps against that full %d-step run, for scale.</p>%s'
                    '<div class="wrap"><table class="summary"><thead><tr><th>checkpoint</th>%s<th>20 steps<br>full</th>'
                    '<th>20 steps<br>PSNR vs full %d</th><th>peak VRAM<br>full → LiteCa</th></tr></thead><tbody>%s</tbody></table></div>'
                    % (" and ".join(map(str, LC_STEPS)), LC_STEPS[-1],
                       note("h3p:liteca") and '<p class="verdict">%s</p>' % note("h3p:liteca"),
                       "".join('<th colspan="4">%d steps<br>full · LiteCa · speed-up · PSNR</th>' % n for n in LC_STEPS),
                       LC_STEPS[-1], "".join(lrows)))

    secs = []
    for s in h3pb.SCENES:
        sid = s[0]
        cols = []
        for cfg, _, name, sub in H3P_CFG:
            v = get(cfg, sid)
            if not v:
                continue
            rel = link(v["outputs"][0], "v/h3p/%s_%s.mp4" % (sid, cfg))
            d = dist.get("%s/%s" % (cfg, sid))
            extra = "" if d is None else ' · <span class="mute">%.1f dB vs original</span>' % d
            cols.append('<div class="clip"><h3>%s</h3><p class="sub">%s</p><video src="%s" controls loop muted playsinline preload="metadata"></video>'
                        '<ul><li><b>%s</b>%s</li></ul></div>' % (name, sub, rel, fmt_s(v["exec_s"]), extra))
        rows = []
        for n in STEPS:
            sc = []
            for cfg, _, name, sub in H3P_CFG:
                v = get(cfg, sid, n)
                if not v:
                    continue
                rel = link(v["outputs"][0], "v/h3p/%s_%s_s%d.mp4" % (sid, cfg, n))
                d = dist.get("%s/%s@%d" % (cfg, sid, n))
                extra = "" if d is None else ' · <span class="mute">%.1f dB vs original</span>' % d
                sc.append('<div class="clip"><h3>%s</h3><video src="%s" controls loop muted playsinline preload="metadata"></video>'
                          '<ul><li><b>%s</b>%s</li></ul></div>' % (name, rel, fmt_s(v["exec_s"]), extra))
            if sc:
                rows.append('<h3 class="steps">%d steps</h3><div class="grid" style="--cols:%d">%s</div>' % (n, min(len(sc), 4), "".join(sc)))
            lc = []
            for cfg, _, name, sub in H3P_CFG:
                v = get_lc(cfg, sid, n) if n in LC_STEPS else None
                if not v:
                    continue
                rel = link(v["outputs"][0], "v/h3p/%s_%s_s%dlc.mp4" % (sid, cfg, n))
                d, full = dist.get("%s/%s@%dlc" % (cfg, sid, n)), get(cfg, sid, n)
                extra = "" if d is None else ' · <span class="mute">%.1f dB vs full %d</span>' % (d, n)
                if full:
                    extra += ' · <span class="good">%.2f×</span>' % (full["exec_s"] / v["exec_s"])
                lc.append('<div class="clip"><h3>%s</h3><video src="%s" controls loop muted playsinline preload="metadata"></video>'
                          '<ul><li><b>%s</b>%s</li></ul></div>' % (name, rel, fmt_s(v["exec_s"]), extra))
            if lc:
                rows.append('<h3 class="steps">%d steps · LiteCa</h3><div class="grid" style="--cols:%d">%s</div>'
                            % (n, min(len(lc), 4), "".join(lc)))
        inputs = ""
        if s[4]:
            ims = [(s[4], "first frame")] + ([(s[5], "last frame")] if s[5] else [])
            inputs = '<div class="grid inputs" style="--cols:6">%s</div>' % "".join(
                '<figure style="margin:0"><img src="%s" alt=""><figcaption class="sub">%s</figcaption></figure>'
                % (link(os.path.join(REPO, "workflows", "minimax-h3", "assets", f), "in/" + f), cap) for f, cap in ims)
        secs.append('<section id="%s"><h2>%s <code>%dx%d · 124 frames · seed %d</code></h2>%s'
                    '<details><summary class="sub">prompt</summary><pre>%s</pre></details>%s'
                    '%s<div class="grid" style="--cols:%d">%s</div>%s</section>'
                    % (sid, HF_TITLES[sid], s[2], s[3], h3pb.SEED, note("h3p:" + sid) and '<p class="verdict">%s</p>' % note("h3p:" + sid),
                       html.escape(s[1]), inputs, '<h3 class="steps">20 steps</h3>' if rows else "",
                       min(len(cols), 4), "".join(cols), "".join(rows)))
    body = ("<h1>MiniMax-H3: original bf16 vs pruned vs int8</h1><p class=\"lede\">%s</p>%s%s%s"
            % (note("h3p:lede"), table, note("h3p:verdict") + steps_table + lc_table, "".join(secs)))
    page("H3 original vs pruned vs int8", body, "h3prec.html")


# ---------------------------------------------------------------- hyperflow
HF_CFG = [("h3_bf16", "MiniMax-H3 · original bf16", "unpruned release weights · 20 steps · res_multistep"),
          ("h3", "MiniMax-H3", "pruned int8_convrot · 20 steps · res_multistep"),
          ("flash8", "Flash · 8 steps", "Q8_0 GGUF · euler · quality grid"),
          ("flash6", "Flash · 6 steps", "Q8_0 GGUF · euler · default grid"),
          ("flash4", "Flash · 4 steps", "Q8_0 GGUF · euler · speed grid"),
          ("flash6_q4", "Flash · 6 steps · Q4_K_M", "Q4_K_M GGUF (9.1 GB) · euler")]
HF_TITLES = {"ocean": "Ocean wave (short prompt)", "cafe": "Café conversation", "crosswalk": "Crosswalk crowd in rain",
             "potter": "Potter at the wheel", "fox": "Fox dives into snow", "wok": "Flaming wok toss",
             "drummer": "Jazz drummer solo", "i2v_sarychev": "Sarychev eruption, push-in (image → video)",
             "flf2v_sarychev": "Sarychev eruption (first + last frame → video)",
             "hd_crosswalk": "Crosswalk crowd · 1344×768", "hd_fox": "Fox dives into snow · 1344×768",
             "hd_wok": "Flaming wok toss · 1344×768",
             "anime": "Style · anime: bicycle down to the sea", "surreal": "Style · surreal: piano in the desert",
             "fantasy": "Style · fantasy: knight and rune arch", "scifi": "Style · sci-fi: starship lift-off"}
# style-coverage scenes (hyperflow bench PROMPTS) get their own sections but stay out of the
# timing / PSNR means, so the summary tables keep describing the original 7 + 2 + 3 runs
STYLE_SCENES = ("anime", "surreal", "fantasy", "scifi")


def scene_group(sid):
    if sid.startswith("hd_"):
        return "hd"
    if "sarychev" in sid:
        return "img"
    return "style" if sid in STYLE_SCENES else "t2v"


def hyperflow():
    sys.path.insert(0, os.path.join(REPO, "workflows", "hyperflow-h3-flash"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("hfb", os.path.join(REPO, "workflows", "hyperflow-h3-flash", "bench.py"))
    hfb = importlib.util.module_from_spec(spec); spec.loader.exec_module(hfb)
    scenes = {s[0]: s for s in hfb.SCENES}
    r = json.load(open(os.path.join(NM, "hyperflow", "results.json")))
    r.update(h3_original())
    groups = {}
    for k, v in r.items():
        if "_cold" in k:
            continue
        res = scene_group(v["scene"])
        groups.setdefault((v["config"], res), []).append(v["exec_s"])
    m = {k: st.mean(v) for k, v in groups.items()}
    peak = {}
    for k, v in r.items():
        if v.get("config"):
            peak[v["config"]] = max(peak.get(v["config"], 0), v["peak_vram_mib"])

    rows = []
    for cfg, name, sub in HF_CFG:
        def cell(res):
            if (cfg, res) not in m:
                return '<td class="n mute">—</td><td class="mute">—</td>'
            x = m[(cfg, res)]
            sp = m[("h3", res)] / x
            cls = "mute" if cfg == "h3" else ("good" if sp >= 1 else "bad")
            return '<td class="n">%.1f s</td><td class="%s">%s</td>' % (x, cls, "baseline" if cfg == "h3" else "%.2f×" % sp)
        if "%s/_cold" % cfg not in r:
            continue
        rows.append("<tr><th>%s<br><span class=\"sub\">%s</span></th>%s%s%s<td class=\"n\">%.1f s</td><td class=\"n\">%s</td></tr>"
                    % (name, sub, cell("t2v"), cell("img"), cell("hd"), r["%s/_cold" % cfg]["exec_s"], gib(peak[cfg])))
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>config</th><th colspan="2">text → video<br>864×480 · 7 prompts</th>'
             '<th colspan="2">image → video / FLF2V<br>704×576 · 2 runs</th><th colspan="2">text → video<br>1344×768 · 3 prompts</th>'
             '<th>first run<br>(cold, model load)</th><th>peak VRAM<br>(whole GPU)</th></tr></thead><tbody>%s</tbody></table></div>' % "".join(rows))

    secs = []
    for sid, s in scenes.items():
        cfgs = [c for c in HF_CFG if c[0] in s[6] or c[0] == "h3_bf16"]
        cols = []
        for cfg, name, sub in cfgs:
            v = r.get("%s/%s" % (cfg, sid))
            if not v:
                continue
            rel = link(v["outputs"][0], "v/hf/%s_%s.mp4" % (sid, cfg))
            sp = r["h3/%s" % sid]["exec_s"] / v["exec_s"]
            ratio = "" if cfg == "h3" else ' <span class="%s">%.2f× vs H3</span>' % ("good" if sp >= 1 else "bad", sp)
            cols.append('<div class="clip"><h3>%s</h3><p class="sub">%s</p><video src="%s" controls loop muted playsinline preload="metadata"></video>'
                        '<ul><li><b>%s</b>%s</li></ul></div>' % (name, sub, rel, fmt_s(v["exec_s"]), ratio))
        inputs = ""
        if s[4]:
            ims = [(s[4], "first frame")] + ([(s[5], "last frame")] if s[5] else [])
            inputs = '<div class="grid inputs" style="--cols:6">%s</div>' % "".join(
                '<figure style="margin:0"><img src="%s" alt=""><figcaption class="sub">%s</figcaption></figure>'
                % (link(os.path.join(REPO, "workflows", "minimax-h3", "assets", f), "in/" + f), cap) for f, cap in ims)
        secs.append('<section id="%s"><h2>%s <code>%dx%d · 124 frames · seed %d</code></h2>%s'
                    '<details><summary class="sub">prompt</summary><pre>%s</pre></details>%s'
                    '<div class="grid" style="--cols:%d">%s</div></section>'
                    % (sid, HF_TITLES[sid], s[2], s[3], hfb.SEED, note("hf:" + sid) and '<p class="verdict">%s</p>' % note("hf:" + sid),
                       html.escape(s[1]), inputs, min(len(cols), 3), "".join(cols)))
    body = ("<h1>HyperFlow H3 Flash vs MiniMax-H3</h1><p class=\"lede\">%s</p>%s%s%s"
            % (note("hf:lede"), table, note("hf:verdict"), "".join(secs)))
    page("H3 Flash vs H3", body, "hyperflow.html")
    return m, peak, r


# ---------------------------------------------------------------- pi-h3
# (config, results source, name, sub): h3 / flash6 are the hyperflow bench's
# runs of the same prompts, sizes and seed, reused rather than re-rendered.
PI_CFG = [("h3_bf16", "h3prec", "MiniMax-H3 · original bf16", "unpruned release weights · 20 steps · res_multistep"),
          ("h3", "hyperflow", "MiniMax-H3", "pruned int8_convrot · 20 steps · res_multistep · dense"),
          ("flash6", "hyperflow", "HyperFlow Flash · 6 steps", "Q8_0 GGUF · euler · dense"),
          ("pi4", "pih3", "pi-H3 · 4 steps", "DWD adapter · Spark-Attn · no VAE decode"),
          ("pi2", "pih3", "pi-H3 · 2 steps", "DWD adapter · Spark-Attn · no VAE decode"),
          ("pi2_vae", "pih3", "pi-H3 · 2 steps · VAE", "non-DWD adapter · Spark-Attn · VAE decode"),
          ("pi2_dense", "pih3", "pi-H3 · 2 steps · dense", "DWD adapter · dense attention"),
          ("pi4_native", "pih3", "pi-H3 · 4 steps · 0.48.0", "DWD adapter · core spark-attn (the Spark-H3 node fails on 0.48.0)"),
          ("pi2_native", "pih3", "pi-H3 · 2 steps · 0.48.0", "DWD adapter · core spark-attn (the Spark-H3 node fails on 0.48.0)")]


def pih3():
    import importlib.util
    spec = importlib.util.spec_from_file_location("pib", os.path.join(REPO, "workflows", "pi-h3", "bench.py"))
    pib = importlib.util.module_from_spec(spec); spec.loader.exec_module(pib)
    src = {"hyperflow": json.load(open(os.path.join(NM, "hyperflow", "results.json"))),
           "pih3": json.load(open(os.path.join(NM, "pih3", "results.json"))),
           "h3prec": h3_original()}
    where = {c[0]: c[1] for c in PI_CFG}

    def get(cfg, sid):
        return src[where[cfg]].get("%s/%s" % (cfg, sid))

    groups, peak = {}, {}
    for cfg, _, _, _ in PI_CFG:
        for s in pib.SCENES:
            v = get(cfg, s[0])
            if not v or v.get("status") != "success":
                continue
            res = scene_group(s[0])
            groups.setdefault((cfg, res), []).append(v["exec_s"])
            peak[cfg] = max(peak.get(cfg, 0), v["peak_vram_mib"])
    m = {k: st.mean(v) for k, v in groups.items()}

    rows = []
    for cfg, s_, name, sub in PI_CFG:
        def cell(res):
            if (cfg, res) not in m:
                return '<td class="n mute">—</td><td class="mute">—</td>'
            x = m[(cfg, res)]
            if cfg == "h3":
                return '<td class="n">%.1f s</td><td class="mute">baseline</td>' % x
            sp = m[("h3", res)] / x
            return '<td class="n">%.1f s</td><td class="%s">%.1f×</td>' % (x, "good" if sp >= 1 else "bad", sp)
        cold = src[s_].get("%s/_cold" % cfg, {}).get("exec_s")
        if cold is None:
            continue
        rows.append("<tr><th>%s<br><span class=\"sub\">%s</span></th>%s%s%s<td class=\"n\">%s</td><td class=\"n\">%s</td></tr>"
                    % (name, sub, cell("t2v"), cell("img"), cell("hd"), fmt_s(cold), gib(peak.get(cfg))))
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>config</th><th colspan="2">text → video<br>864×480 · 7 prompts</th>'
             '<th colspan="2">image → video / FLF2V<br>704×576 · 2 runs</th><th colspan="2">text → video<br>1344×768 · 3 prompts</th>'
             '<th>first run<br>(cold, model load)</th><th>peak VRAM<br>(whole GPU)</th></tr></thead><tbody>%s</tbody></table></div>' % "".join(rows))

    secs = []
    for s in pib.SCENES:
        sid = s[0]
        cols = []
        for cfg, _, name, sub in PI_CFG:
            v = get(cfg, sid)
            if not v or v.get("status") != "success":
                continue
            rel = link(v["outputs"][0], "v/pi/%s_%s.mp4" % (sid, cfg))
            h3v = get("h3", sid)
            sp = h3v["exec_s"] / v["exec_s"] if h3v else None
            ratio = "" if cfg == "h3" or not sp else ' <span class="%s">%.1f× vs H3</span>' % ("good" if sp >= 1 else "bad", sp)
            cols.append('<div class="clip"><h3>%s</h3><p class="sub">%s</p><video src="%s" controls loop muted playsinline preload="metadata"></video>'
                        '<ul><li><b>%s</b>%s</li></ul></div>' % (name, sub, rel, fmt_s(v["exec_s"]), ratio))
        inputs = ""
        if s[4]:
            ims = [(s[4], "first frame")] + ([(s[5], "last frame")] if s[5] else [])
            inputs = '<div class="grid inputs" style="--cols:6">%s</div>' % "".join(
                '<figure style="margin:0"><img src="%s" alt=""><figcaption class="sub">%s</figcaption></figure>'
                % (link(os.path.join(REPO, "workflows", "minimax-h3", "assets", f), "in/" + f), cap) for f, cap in ims)
        secs.append('<section id="%s"><h2>%s <code>%dx%d · 124 frames · seed %d</code></h2>%s'
                    '<details><summary class="sub">prompt</summary><pre>%s</pre></details>%s'
                    '<div class="grid" style="--cols:%d">%s</div></section>'
                    % (sid, HF_TITLES[sid], s[2], s[3], pib.SEED, note("pi:" + sid) and '<p class="verdict">%s</p>' % note("pi:" + sid),
                       html.escape(s[1]), inputs, min(len(cols), 3), "".join(cols)))
    body = ("<h1>pi-H3: MiniMax-H3 in 2–4 steps</h1><p class=\"lede\">%s</p>%s%s%s"
            % (note("pi:lede"), table, note("pi:verdict"), "".join(secs)))
    page("pi-H3 vs H3", body, "pih3.html")


# ---------------------------------------------------------------- p-h3-image
PH_CFG = [("klein", "FLUX.3 Klein", "int8_convrot · 16 steps euler"),
          ("zimage", "Z-Image Turbo", "int8_convrot · 8 steps res_multistep"),
          ("krea2", "Krea-2 Turbo", "int8_convrot · 8 steps euler"),
          ("ph3_1mp", "P-H3-Image · same size", "int8_convrot · 8 steps · ~1 MP"),
          ("ph3_4mp", "P-H3-Image · 4 MP", "int8_convrot · 8 steps"),
          ("ph3_8mp", "P-H3-Image · 8 MP", "int8_convrot · 8 steps · card's recommended size"),
          ("h3img_1mp", "MiniMax-H3-Image · same size", "int8_convrot · 6 steps euler · ~1 MP"),
          ("h3img_4mp", "MiniMax-H3-Image · 4 MP", "int8_convrot · 6 steps · template default"),
          ("h3img_16mp", "MiniMax-H3-Image · 16 MP", "int8_convrot · 6 steps · card's recommended size"),
          ("ideogram46_raw", "Ideogram 4.6", "int8_convrot · 12 steps · prompt verbatim · ComfyUI 0.48.0"),
          ("ideogram46", "Ideogram 4.6 · Magic Prompt", "int8_convrot · 12 steps · its 8B VLM rewrites the prompt first (time included)"),
          ("ming02", "Ming-Image 0.2 Design", "int8_convrot · 12 steps euler · ComfyUI 0.48.0")]


def ph3():
    r = json.load(open(os.path.join(NM, "ph3", "results.json")))
    h3f = os.path.join(NM, "h3img", "results.json")
    if os.path.exists(h3f):
        r.update({k: v for k, v in json.load(open(h3f)).items() if v.get("status", "success") == "success"})
    m048 = os.path.join(NM, "m048", "ph3.json")  # workflows/run.py ph3
    if os.path.exists(m048):
        r.update({k: v for k, v in json.load(open(m048)).items() if v.get("status") == "success"})
    cfg_present = [c for c in PH_CFG if any(v.get("config") == c[0] for v in r.values())]
    prompts = json.load(open(os.path.join(REPO, "workflows", "p-h3-image", "prompts.json")))
    sys.path.insert(0, os.path.join(REPO, "workflows", "p-h3-image"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("phb", os.path.join(REPO, "workflows", "p-h3-image", "bench.py"))
    phb = importlib.util.module_from_spec(spec); spec.loader.exec_module(phb)

    def stats(cfg):
        xs = [v for k, v in r.items() if v.get("config") == cfg]
        return (st.mean(x["exec_s"] for x in xs), max(x["peak_vram_mib"] for x in xs),
                st.mean(x["width"] * x["height"] for x in xs) / 1e6, len(xs))

    rows = []
    groups = {"klein": "At the study's ~1 MP sizes", "ph3_4mp": "At each model's native resolution",
              "ph3_short_raw": "P-H3-Image prompt upsampler (one-line requests)"}
    order = [c for c in cfg_present if c[0] in ("klein", "zimage", "krea2", "ph3_1mp", "h3img_1mp", "ideogram46_raw", "ideogram46", "ming02")]
    order += [c for c in cfg_present if c[0] in ("ph3_4mp", "ph3_8mp", "h3img_4mp", "h3img_16mp")]
    for cfg, name, sub in order + [("ph3_short_raw", "P-H3-Image · short request", "8 MP 1:1, prompt verbatim"),
                                   ("ph3_short_ups", "P-H3-Image · short request + upsampler", "8 MP 1:1, Qwen3.5-9B upsampler first")]:
        if cfg in groups:
            rows.append('<tr class="grp"><th colspan="7">%s</th></tr>' % groups[cfg])
        t, pk, mp, n = stats(cfg)
        rows.append('<tr><th>%s<br><span class="sub">%s</span></th><td class="n">%d</td><td class="n">%.1f MP</td><td class="n"><b>%.1f s</b></td>'
                    '<td class="n">%.2f s/MP</td><td class="n">%.1f s</td><td class="n">%s</td></tr>'
                    % (name, sub, n, mp, t, t / mp, r["%s/_cold" % cfg]["exec_s"], gib(pk)))
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>model</th><th>images</th><th>mean size</th><th>mean time (warm)</th>'
             '<th>time per MP</th><th>first run (cold)</th><th>peak VRAM (whole GPU)</th></tr></thead><tbody>%s</tbody></table></div>'
             % "".join(rows))

    secs = []
    for n, p in prompts.items():
        cols = []
        for cfg, name, sub in cfg_present:
            v = r.get("%s/%s" % (cfg, n))
            if not v:
                continue
            src = v["outputs"][0]
            thumb = web_jpg(src, "img/ph3/%s_%s.jpg" % (n, cfg), 1400)
            full = link(src, "png/ph3/%s_%s.png" % (n, cfg))
            tw, th = (1400, round(1400 * v["height"] / v["width"])) if v["width"] >= v["height"] else \
                (round(1400 * v["width"] / v["height"]), 1400)
            cols.append('<div class="clip"><h3>%s</h3><a href="%s"><img src="%s" width="%d" height="%d" loading="lazy" alt="%s"></a>'
                        '<ul><li><b>%s</b> · %d×%d</li></ul></div>' % (name, full, thumb, tw, th, html.escape(name),
                                                                        fmt_s(v["exec_s"]), v["width"], v["height"]))
        secs.append('<section id="%s"><h2>%s <code>seed %d</code></h2>%s<details><summary class="sub">prompt</summary><pre>%s</pre></details>'
                    '<div class="grid auto">%s</div></section>'
                    % (n, n.replace("_", " "), phb.SEED,
                       "".join('<p class="verdict">%s</p>' % note(k + n) for k in ("ph:", "h3i:") if note(k + n)),
                       html.escape(p["prompt"]), "".join(cols)))

    up = []
    for n, req in phb.SHORT.items():
        cols = []
        for cfg, lab in (("ph3_short_raw", "request as-is"), ("ph3_short_ups", "through the prompt upsampler")):
            v = r["%s/%s" % (cfg, n)]
            thumb = web_jpg(v["outputs"][0], "img/ph3/%s_%s.jpg" % (n, cfg), 1400)
            full = link(v["outputs"][0], "png/ph3/%s_%s.png" % (n, cfg))
            cols.append('<div class="clip"><h3>%s</h3><a href="%s"><img src="%s" loading="lazy" alt=""></a><ul><li><b>%s</b></li></ul></div>'
                        % (lab, full, thumb, fmt_s(v["exec_s"])))
        ex = NOTES.get("ups_text:" + n, "")
        up.append('<div><h3>&ldquo;%s&rdquo;</h3>%s<div class="grid" style="--cols:2">%s</div></div>'
                  % (html.escape(req), ex and '<details><summary class="sub">upsampled prompt</summary><pre>%s</pre></details>' % html.escape(ex),
                     "".join(cols)))
    upsec = '<section id="upsampler"><h2>Prompt upsampler on one-line requests</h2>%s<div class="grid" style="--cols:2">%s</div></section>' % (
        note("ph:upsampler"), "".join(up))
    body = ('<h1>P-H3-Image and MiniMax-H3-Image vs FLUX.3 Klein, Z-Image Turbo and Krea-2 Turbo</h1><p class="lede">%s</p>%s%s%s%s%s%s'
            % (note("ph:lede"), table, note("ph:verdict"), note("h3i:verdict") + note("m048:ph3"), upsec, note("ph:edit_section"), "".join(secs)))
    page("Image Model Comparison", body, "ph3.html")
    return {cfg: stats(cfg) for cfg, _, _ in cfg_present}


# ---------------------------------------------------------------- relayvsr
VSR_M = [("lanczos", "Lanczos (ffmpeg)", "plain resize"),
         ("esrgan", "RealESRGAN x4plus", "per-frame GAN upscaler"),
         ("relayvsr", "RelayVSR", "1 keyframe step + Flash decoder")]
VSR_CROP = {  # source-relative crop (x, y, w, h) fractions, chosen per clip (frame-60 subject)
    "default": (0.30, 0.30, 0.35, 0.35),
    "crosswalk_h3": (0.40, 0.45, 0.25, 0.30), "crosswalk_flash": (0.40, 0.45, 0.25, 0.30),
    "fox_h3": (0.30, 0.10, 0.30, 0.50), "fox_flash": (0.55, 0.15, 0.30, 0.50),
    "cafe_flash": (0.06, 0.20, 0.30, 0.45), "wok_flash": (0.35, 0.45, 0.35, 0.45),
    "sarychev_flash": (0.20, 0.05, 0.40, 0.45),
    "hd_crosswalk_flash": (0.25, 0.35, 0.35, 0.45), "hd_fox_h3": (0.55, 0.20, 0.40, 0.50)}


# ---------------------------------------------------------------- open-h3-regenerate-2k
RG_COLS = [("draft", "Draft · 1344×768", "lanczos to 2560×1440 for the crop"),
           ("relayvsr", "RelayVSR ×2", "2688×1536, plain video SR of the draft"),
           ("regen", "Regenerate 2K", "2560×1440 · 3 steps · Spark-Attn"),
           ("regen_dense", "Regenerate 2K · dense", "2560×1440 · 3 steps · dense attention"),
           ("ic", "Regenerate 2K-IC", "2560×1440 · up3 · draft in context · Spark-Attn")]
# same merged LoRA, different conversions / ranks; all Spark-Attn speed on pruned int8
RG_LORA_COLS = [("regen", "LoRA · DrakenZA full", "the default above"),
                ("regen_rkss576", "LoRA · Rkss r576", "independent exact conversion"),
                ("regen_r128", "LoRA · DrakenZA r128", "1.9 GB"),
                ("regen_rkss64", "LoRA · Rkss r64", "1.0 GB, adaptive-rank SVD")]
RG_SRC = {"h3": "MiniMax-H3 draft (pruned int8, 20 steps)", "pi4": "pi-H3 draft (4 steps)"}
RG_CROP = {"hd_crosswalk": (0.36, 0.30, 0.30, 0.30), "hd_fox": (0.34, 0.35, 0.30, 0.30),
           "hd_wok": (0.40, 0.25, 0.30, 0.30)}


def crop_2k(src, dst_rel, frac):
    """The same frame-relative window of any clip, at 2560x1440 scale (lanczos when the clip is not 2560x1440)."""
    dst = os.path.join(SITE, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        x, y, cw, ch = frac
        vf = "scale=2560:1440:flags=lanczos,crop=%d:%d:%d:%d" % (int(2560 * cw) // 2 * 2, int(1440 * ch) // 2 * 2,
                                                                 int(2560 * x) // 2 * 2, int(1440 * y) // 2 * 2)
        ffmpeg("-i", src, "-vf", vf, "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", "-an", dst)
    return dst_rel


def db(x):
    """PSNR for display; ffmpeg reports inf for frame-identical clips."""
    return "identical" if x == float("inf") else "%.1f dB" % x


def regen2k():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rgb", os.path.join(REPO, "workflows", "regen-2k", "bench.py"))
    rgb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rgb)
    r = json.load(open(os.path.join(NM, "regen2k", "results.json")))
    for extra in sorted(glob.glob(os.path.join(NM, "regen2k", "results_*.json"))):
        r.update(json.load(open(extra)))
    ok = lambda k: r.get(k) if r.get(k, {}).get("status") == "success" else None  # noqa: E731

    cache_f = os.path.join(NM, "regen2k", "psnr.json")
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}

    def vs_draft(key, name):
        """PSNR of a 2K output against its draft upscaled to the same size: how much the pass repaints."""
        if key not in cache:
            v, d = ok(key), ok("draft/" + name)
            out = subprocess.run(["ffmpeg", "-v", "info", "-i", v["outputs"][0], "-i", d["outputs"][0], "-lavfi",
                                  "[0:v]scale=2560:1440:flags=lanczos[a];[1:v]scale=2560:1440:flags=lanczos[b];[a][b]psnr",
                                  "-f", "null", "-"], capture_output=True, text=True).stderr
            m = re.search(r"PSNR .*average:([0-9.]+|inf)", out)
            cache[key] = float(m.group(1)) if m else None
        return cache[key]

    def vs_full(key, name):
        """PSNR of a LoRA-variant refine against the default (DrakenZA full) refine of the same draft."""
        ck = "vsfull:" + key
        if ck not in cache:
            v, d = ok(key), ok("regen/" + name)
            out = subprocess.run(["ffmpeg", "-v", "info", "-i", v["outputs"][0], "-i", d["outputs"][0], "-lavfi",
                                  "[0:v][1:v]psnr", "-f", "null", "-"], capture_output=True, text=True).stderr
            m = re.search(r"PSNR .*average:([0-9.]+|inf)", out)
            cache[ck] = float(m.group(1)) if m else None
        return cache[ck]

    times, peaks = {}, {}
    for k, v in r.items():
        if v.get("status") != "success":
            continue
        stage, name = k.split("/", 1)
        col = "draft_" + v["source"] if stage == "draft" else stage
        times.setdefault(col, []).append(v["exec_s"])
        peaks[col] = max(peaks.get(col, 0), v.get("peak_vram_mib") or 0)
    rows = []
    for col, name, sub in [("draft_h3", "Draft · MiniMax-H3", "1344×768 · pruned int8 · 20 steps"),
                           ("draft_pi4", "Draft · pi-H3", "1344×768 · 4 steps · Spark-Attn"),
                           ("relayvsr", "RelayVSR ×2", "of either draft"),
                           ("regen", "Regenerate 2K", "pruned int8 + LoRA · Spark-Attn speed"),
                           ("regen_dense", "Regenerate 2K · dense", "pruned int8 + LoRA · H3 drafts only"),
                           ("regen_rkss576", "LoRA · Rkss r576", "same LoRA, independent conversion · Spark"),
                           ("regen_r128", "LoRA · DrakenZA r128", "rank-128 extraction · Spark"),
                           ("regen_rkss64", "LoRA · Rkss r64", "adaptive-rank SVD, 1.0 GB · Spark"),
                           ("ic", "Regenerate 2K-IC", "Ref2VA int8 + HyperFlow 8-step + LMS Sharp + IC LoRA · up3 · Spark"),
                           ("ic_dense", "Regenerate 2K-IC · dense", "as above, dense attention · H3 drafts only")]:
        if col not in times:
            continue
        rd = [vs_draft("%s/%s" % (col, k.split("/", 1)[1]), k.split("/", 1)[1]) for k in r
              if k.startswith(col + "/") and ok(k)] if not col.startswith("draft") else []
        rf = [vs_full("%s/%s" % (col, k.split("/", 1)[1]), k.split("/", 1)[1]) for k in r
              if k.startswith(col + "/") and ok(k) and ok("regen/" + k.split("/", 1)[1])] \
            if col.startswith("regen_") and col != "regen_dense" or col.startswith("ic") else []
        rows.append('<tr><th>%s<br><span class="sub">%s</span></th><td class="n">%.1f s</td><td class="n">%d</td>'
                    '<td class="n">%s</td><td class="n">%s</td><td class="n">%s</td></tr>'
                    % (name, sub, st.mean(times[col]), len(times[col]), gib(peaks[col]),
                       "%.1f dB" % st.mean([x for x in rd if x]) if rd else "—",
                       db(st.mean([x for x in rf if x])) if rf else "—"))
    json.dump(cache, open(cache_f, "w"), indent=1)
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>stage</th><th>time per clip</th><th>clips</th>'
             '<th>peak VRAM<br>(whole GPU)</th><th>PSNR vs draft<br>(both at 2560×1440)</th><th>PSNR vs default<br>Regenerate output</th></tr></thead><tbody>%s</tbody></table></div>'
             % "".join(rows))

    secs = []
    for sid, prompt in rgb.SCENES:
        frac = RG_CROP.get(sid, (0.35, 0.35, 0.3, 0.3))
        for src in rgb.SOURCES:
            name = "%s_%s" % (src, sid)
            full, crops = [], []
            for col, title, sub in RG_COLS:
                v = ok("%s/%s" % (col, name))
                if not v:
                    continue
                path = v["outputs"][0]
                extra = "" if col == "draft" else " · %.1f dB vs draft" % vs_draft("%s/%s" % (col, name), name)
                full.append('<div class="clip"><h3>%s</h3><p class="sub">%s</p><video src="%s" controls loop muted playsinline preload="metadata"></video>'
                            '<ul><li><b>%s</b>%s</li></ul></div>'
                            % (title, sub, link(path, "v/rg/%s_%s.mp4" % (name, col)), fmt_s(v["exec_s"]), extra))
                crops.append('<div class="clip"><h3>%s · crop</h3><video src="%s" controls loop muted playsinline preload="metadata"></video></div>'
                             % (title, crop_2k(path, "v/rg/%s_%s_crop.mp4" % (name, col), frac)))
            if not full:
                continue
            lcrops = []
            for col, title, sub in RG_LORA_COLS:
                v = ok("%s/%s" % (col, name))
                if not v:
                    continue
                extra = "" if col == "regen" else " · %s vs full" % db(vs_full("%s/%s" % (col, name), name))
                lcrops.append('<div class="clip"><h3>%s · crop</h3><p class="sub">%s%s</p><video src="%s" controls loop muted playsinline preload="metadata"></video></div>'
                              % (title, sub, extra, crop_2k(v["outputs"][0], "v/rg/%s_%s_crop.mp4" % (name, col), frac)))
            lora_html = ('<h3 class="sub">LoRA variants (same crop)</h3><div class="grid" style="--cols:%d">%s</div>'
                         % (len(lcrops), "".join(lcrops))) if len(lcrops) > 1 else ""
            n = len(full)
            secs.append('<section id="%s"><h2>%s <code>%s · seed %d</code></h2>%s'
                        '<details><summary class="sub">prompt</summary><pre>%s</pre></details>'
                        '<div class="grid" style="--cols:%d">%s</div>'
                        '<p class="sub">Crops: the same window (%d%%×%d%% of the frame) of every clip at 2560×1440 scale, so 1:1 is real output pixels for the 2K pass.</p>'
                        '<div class="grid" style="--cols:%d">%s</div>%s</section>'
                        % (name, HF_TITLES[sid], RG_SRC[src], rgb.SEED,
                           note("rg:" + name) and '<p class="verdict">%s</p>' % note("rg:" + name),
                           html.escape(prompt), n, "".join(full), frac[2] * 100, frac[3] * 100, n, "".join(crops), lora_html))
    json.dump(cache, open(cache_f, "w"), indent=1)
    body = ("<h1>Open-H3-Regenerate-2K: 1344×768 H3 drafts regenerated at 2560×1440</h1><p class=\"lede\">%s</p>%s%s%s"
            % (note("rg:lede"), table, note("rg:verdict") + note("rg:variants"), "".join(secs)))
    page("Open-H3-Regenerate-2K", body, "regen2k.html")


def vsr_crop_video(src, dst_rel, frac, factor, w, h, upscaled=True):
    """Crop the same source-relative window; source crop is nearest-scaled to output size for an 'orig' view."""
    dst = os.path.join(SITE, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return dst_rel
    x, y, cw, ch = frac
    W, H = (w * factor, h * factor) if upscaled else (w, h)
    cx, cy = int(W * x) // 2 * 2, int(H * y) // 2 * 2
    cw_, ch_ = int(W * cw) // 2 * 2, int(H * ch) // 2 * 2
    vf = "crop=%d:%d:%d:%d" % (cw_, ch_, cx, cy)
    if not upscaled:
        vf += ",scale=%d:%d:flags=neighbor" % (cw_ * factor, ch_ * factor)
    ffmpeg("-i", src, "-vf", vf, "-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", "-an", dst)
    return dst_rel


def relayvsr():
    r = json.load(open(os.path.join(NM, "relayvsr", "results.json")))
    rows, secs = [], []
    for sid, d in r.items():
        if sid.startswith("_"):
            continue
        f, w, h = d["factor"], d["w"], d["h"]
        ref_fl = (d.get("src_stats") or {}).get("flicker") or (d.get("lanczos") or {}).get("flicker")
        cells = []
        for m, name, _ in VSR_M:
            v = d.get(m)
            if not v or v.get("status") != "success":
                cells.append('<td class="mute" colspan="4">—</td>'); continue
            cells.append('<td class="n">%s</td><td class="n">%.2f dB / %.3f</td><td class="n">%.2f</td><td class="n">%.2f</td>'
                         % (fmt_s(v.get("exec_s")), v["psnr"], v["ssim"], v["blur"], (v["flicker"] / ref_fl) if ref_fl else float("nan")))
        rows.append('<tr><th><a href="#%s">%s</a><br><span class="sub">%dx%d → %dx%d (x%d)</span></th>%s</tr>'
                    % (sid, sid, w, h, w * f, h * f, f, "".join(cells)))
        frac = VSR_CROP.get(sid, VSR_CROP["default"])
        cols = ['<div class="clip"><h3>Source (nearest ×%d)</h3><p class="sub">%dx%d original pixels</p>'
                '<video src="%s" controls loop muted playsinline preload="metadata"></video><ul><li><a href="%s">full source clip</a></li></ul></div>'
                % (f, w, h, vsr_crop_video(d["src"], "v/vsr/%s_src_crop.mp4" % sid, frac, f, w, h, upscaled=False),
                   link(d["src"], "v/vsr/%s_src.mp4" % sid))]
        for m, name, sub in VSR_M:
            v = d.get(m)
            if not v or v.get("status") != "success":
                continue
            cols.append('<div class="clip"><h3>%s</h3><p class="sub">%s</p><video src="%s" controls loop muted playsinline preload="metadata"></video>'
                        '<ul><li><b>%s</b> · fidelity %.1f dB · blur %.2f</li><li><a href="%s">full %dx%d clip</a></li></ul></div>'
                        % (name, sub, vsr_crop_video(v["out"], "v/vsr/%s_%s_crop.mp4" % (sid, m), frac, f, w, h),
                           fmt_s(v.get("exec_s")), v["psnr"], v["blur"], link(v["out"], "v/vsr/%s_%s.mp4" % (sid, m)), w * f, h * f))
        secs.append('<section id="%s"><h2>%s <code>%dx%d → x%d</code></h2>%s<p class="sub">Crops are the same source-relative window '
                    '(%d%%×%d%% of the frame) at 1:1 output pixels; videos start together if you press play on each.</p>'
                    '<div class="grid" style="--cols:4">%s</div></section>'
                    % (sid, sid.replace("_", " "), w, h, f, note("vsr:" + sid) and '<p class="verdict">%s</p>' % note("vsr:" + sid),
                       frac[2] * 100, frac[3] * 100, "".join(cols)))
    head = "".join('<th colspan="4">%s</th>' % n for _, n, _ in VSR_M)
    sub = "<th></th>" + "<th>time</th><th>fidelity<br>PSNR / SSIM</th><th>blur<br>(lower = sharper)</th><th>flicker<br>vs source</th>" * 3
    table = '<div class="wrap"><table class="summary"><thead><tr><th>source</th>%s</tr><tr>%s</tr></thead><tbody>%s</tbody></table></div>' % (head, sub, "".join(rows))
    body = '<h1>RelayVSR on H3 and H3 Flash generations</h1><p class="lede">%s</p>%s%s%s' % (note("vsr:lede"), table, note("vsr:verdict"), "".join(secs))
    page("RelayVSR Upscaling", body, "relayvsr.html")
    return r


# ---------------------------------------------------------------- image + video upscaling
UP_M = [("gt", "Ground truth", "the original crop"),
        ("lanczos", "Lanczos", "plain resize"),
        ("esrgan", "RealESRGAN x4plus", "GAN, per image"),
        ("relayvsr", "RelayVSR", "1-step video SR, still as 1 frame"),
        ("seedvr2_3b", "SeedVR2 3B", "1-step restoration · int8"),
        ("seedvr2_7b", "SeedVR2 7B", "1-step restoration · int8"),
        ("seedvr2_7b_sharp", "SeedVR2 7B sharp", "1-step restoration · int8"),
        ("pid_flux1_4step", "PiD 1.5 · FLUX.1 VAE", "decoder, 4-step distilled"),
        ("pid_flux2_4step", "PiD 1.5 · FLUX.2 VAE", "decoder, 4-step distilled"),
        ("pid_qwenimage_4step", "PiD 1.5 · Qwen-Image VAE", "decoder, 4-step distilled"),
        ("k6imagesr_c4", "Kandinsky ImageSR 2.0", "1 step · creativity 4 (default) · bf16"),
        ("k6imagesr_c0", "Kandinsky ImageSR 2.0 · c0", "1 step · creativity 0 (least) · bf16")]
VUP_M = [("relayvsr_x2", "RelayVSR x2", "1 step + Flash decoder"),
         ("seedvr2_3b", "SeedVR2 3B", "1 step · int8"),
         ("seedvr2_7b", "SeedVR2 7B", "1 step · int8"),
         ("seedvr2_7b_sharp", "SeedVR2 7B sharp", "1 step · int8"),
         ("k6vsr_x2", "Kandinsky VSR 2.0", "2 evals / tile · latent upscaler · bf16")]
# x4 has no other method yet; its own table, and a tile after the x2 ones
VUP4_M = [("k6vsr_x4", "Kandinsky VSR 2.0 x4", "2 evals / tile · 4x latent upscaler · bf16"),
          # 4K from 864x480: pre-resize then x4, vs x4 then resize (video_bench.py)
          ("k6vsr_4k", "Kandinsky VSR 2.0 → 4K", "lanczos to 960×540 first, then x4 → 3840×2160"),
          ("k6vsr_x4_lanczos4k", "Kandinsky x4 + lanczos → 4K", "the 3456×1920 x4 output, lanczos to 3840×2160")]


# MiniMax-H3-Image 16 MP renders of the style prompts (2026-12), summarised apart from the original nine
STYLE_STILLS = ("h3_anime_cel", "h3_surreal", "h3_fantasy", "h3_scifi")


def fourk_crops(vr):
    """1:1 crops (frame 60, the fox's face) of the two routes to 4K, next to a lanczos of the source."""
    by = {x["method"]: x for x in vr if x["clip"] == "fox_00001_" and x["status"] == "success"}
    if "k6vsr_4k" not in by or "k6vsr_x4_lanczos4k" not in by:
        return ""
    crop = "select=eq(n\\,60),%scrop=720:720:1260:700"
    cells = [(os.path.join(NM, "hyperflow", "flash6", "fox_00001_.mp4"), "scale=3840:2160:flags=lanczos,", "src",
              "Source, lanczos to 4K", "864×480 → 3840×2160")]
    for m, sub in (("k6vsr_x4_lanczos4k", "x4 (3456×1920), then lanczos · %s"), ("k6vsr_4k", "lanczos to 960×540, then x4 · %s")):
        v = by[m]
        cells.append((repo_path(v["out"]), "", m, dict((a, b) for a, b, _ in VUP4_M)[m], sub % fmt_s(v["exec_s"])))
    figs = []
    for src, pre, tag, name, sub in cells:
        rel = "img/vup/fox_4k_crop_%s.png" % tag
        dst = os.path.join(SITE, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
            ffmpeg("-i", src, "-vf", crop % pre, "-frames:v", "1", dst)
        figs.append('<figure style="margin:0"><img src="%s" alt="" style="width:100%%;display:block"><figcaption>%s'
                    '<span class="sub" style="display:block">%s</span></figcaption></figure>' % (rel, name, sub))
    return ('<h3>4K, two ways: 720×720 at 1:1, frame 60 of the fox</h3><div class="grid" style="--cols:3">%s</div>%s'
            % ("".join(figs), note("up:video_4k")))


def upscale():
    d = os.path.join(NM, "upscale")
    rows = [x for x in json.load(open(os.path.join(d, "upscale_results.json"))) if x.get("psnr") is not None]
    by = {}
    for x in rows:
        m = "relayvsr" if x["method"].startswith("relayvsr") else x["method"]
        by[(x["factor"], m, x["image"])] = x
    images = sorted({x["image"] for x in rows})

    style = [im for im in images if im in STYLE_STILLS]
    base = [im for im in images if im not in STYLE_STILLS]

    def summary(f, names, label="images"):
        out = []
        for m, name, sub in UP_M[1:]:
            xs = [v for (ff, mm, im), v in by.items() if ff == f and mm == m and im in names]
            if not xs:
                continue
            warm = [v["exec_s"] for v in xs if not v["first"]] or [v["exec_s"] for v in xs]
            out.append('<tr><th>%s<br><span class="sub">%s</span></th><td class="n">%.2f dB</td><td class="n">%.3f</td>'
                       '<td class="n">%.2f s</td><td class="n">%s</td></tr>'
                       % (name, sub, st.mean(v["psnr"] for v in xs), st.mean(v["ssim"] for v in xs), st.median(warm),
                          gib(max(v["peak_vram_mib"] for v in xs))))
        return ('<div class="wrap"><table class="summary"><thead><tr><th>x%d · %d %s</th><th>PSNR vs GT</th><th>SSIM</th>'
                '<th>warm time</th><th>peak VRAM</th></tr></thead><tbody>%s</tbody></table></div>' % (f, len(names), label, "".join(out)))

    secs = []
    for f in (4, 2):
        for im in images:
            gt = os.path.join(d, "stills", "gt", im + ".png")
            lr = os.path.join(d, "stills", "lr%d" % f, im + ".png")
            cols = ['<div class="clip"><h3>Input (x%d smaller)</h3><p class="sub">what the upscalers saw</p>'
                    '<a href="%s"><img src="%s" loading="lazy" alt=""></a></div>'
                    % (f, link(lr, "png/up/lr%d_%s.png" % (f, im)), link(lr, "png/up/lr%d_%s.png" % (f, im)))]
            for m, name, sub in UP_M:
                if m == "gt":
                    src, meta = gt, "reference"
                else:
                    v = by.get((f, m, im))
                    if not v:
                        continue
                    src, meta = v["out"], "<b>%s</b> · %.2f dB / %.3f" % (fmt_s(v["exec_s"]), v["psnr"], v["ssim"])
                tag = "x%d_%s_%s" % (f, im, m)
                cols.append('<div class="clip"><h3>%s</h3><p class="sub">%s</p><a href="%s"><img src="%s" loading="lazy" alt="%s"></a>'
                            '<ul><li>%s</li></ul></div>'
                            % (name, sub, link(src, "png/up/%s.png" % tag), web_jpg(src, "img/up/%s.jpg" % tag, 2048, 2),
                               html.escape(name), meta))
            secs.append('<section id="x%d_%s"><h2>%s <code>x%d</code></h2>%s<div class="grid auto">%s</div></section>'
                        % (f, im, im.replace("_", " "), f, note("up:%s" % im) and '<p class="verdict">%s</p>' % note("up:%s" % im),
                           "".join(cols)))

    vr = json.load(open(os.path.join(d, "video_results.json")))
    vsecs, vrows, v4rows = [], [], []
    clips = []
    for x in vr:
        if x["clip"] not in clips:
            clips.append(x["clip"])
    src_dir = os.path.join(NM, "hyperflow", "flash6")
    for c in clips:
        name = c.rstrip("_").replace("_00001", "")
        cols = ['<div class="clip"><h3>Source</h3><p class="sub">864×480, H3 Flash</p><video src="%s" controls loop muted playsinline '
                'preload="metadata"></video></div>' % link(os.path.join(src_dir, c + ".mp4"), "v/vup/%s_src.mp4" % name)]
        cells = []
        for m, mname, sub in VUP_M:
            v = next((x for x in vr if x["clip"] == c and x["method"] == m), None)
            if not v or v["status"] != "success":
                cells.append('<td class="mute" colspan="3">—</td>'); continue
            cells.append('<td class="n">%s</td><td class="n">%.1f dB</td><td class="n">%.2f</td>'
                         % (fmt_s(v["exec_s"]), v["fidelity_db"], v["flicker"]))
            cols.append('<div class="clip"><h3>%s</h3><p class="sub">%s</p><video src="%s" controls loop muted playsinline preload="metadata"></video>'
                        '<ul><li><b>%s</b> · fidelity %.1f dB · flicker %.2f</li></ul></div>'
                        % (mname, sub, link(v["out"], "v/vup/%s_%s.mp4" % (name, m)), fmt_s(v["exec_s"]), v["fidelity_db"], v["flicker"]))
        vrows.append('<tr><th><a href="#v_%s">%s</a></th>%s</tr>' % (name, name, "".join(cells)))
        sizes, w, h = [], None, None
        for f, ms in ((2, VUP_M), (4, VUP4_M)):
            v = next((x for x in vr if x["clip"] == c and x["method"] == ms[0][0] and x["status"] == "success"), None)
            if v:
                sizes.append(v["size"].replace("x", "×"))
                w, h = (int(n) // f for n in v["size"].split("x"))
        if any(x["clip"] == c and x["method"] == "k6vsr_4k" and x["status"] == "success" for x in vr):
            sizes.append("3840×2160")
        for m, mname, sub in VUP4_M:
            v = next((x for x in vr if x["clip"] == c and x["method"] == m and x["status"] == "success"), None)
            if not v:
                continue
            v4rows.append('<tr><th><a href="#v_%s">%s</a></th><td>%s</td><td class="n">%s</td><td class="n">%s</td><td class="n">%s</td>'
                          '<td class="n">%.1f dB</td><td class="n">%.2f</td></tr>'
                          % (name, name, mname, v["size"].replace("x", "×"), fmt_s(v["exec_s"]), gib(v["peak_vram_mib"]),
                             v["fidelity_db"], v["flicker"]))
            cols.append('<div class="clip"><h3>%s</h3><p class="sub">%s</p><video src="%s" controls loop muted playsinline preload="metadata"></video>'
                        '<ul><li><b>%s</b> · fidelity %.1f dB · flicker %.2f</li></ul></div>'
                        % (mname, sub, link(v["out"], "v/vup/%s_%s.mp4" % (name, m)), fmt_s(v["exec_s"]), v["fidelity_db"], v["flicker"]))
        dims = ' <code>%d×%d → %s</code>' % (w, h, " / ".join(sizes)) if sizes else ""
        vsecs.append('<section id="v_%s"><h2>%s%s</h2><div class="grid" style="--cols:%d">%s</div></section>'
                     % (name, name.replace("_", " "), dims, len(cols), "".join(cols)))
    vtable = ('<div class="wrap"><table class="summary"><thead><tr><th>clip</th>%s</tr><tr><th></th>%s</tr></thead><tbody>%s</tbody></table></div>'
              % ("".join('<th colspan="3">%s</th>' % n for _, n, _ in VUP_M),
                 "<th>time</th><th>fidelity</th><th>flicker<br>vs lanczos</th>" * len(VUP_M), "".join(vrows)))
    v4table = v4rows and ('<h2>Video (x4 and 4K, Kandinsky VSR 2.0 only)</h2><div class="wrap"><table class="summary"><thead><tr><th>clip</th><th>method</th>'
                          '<th>output</th><th>time</th><th>peak VRAM*</th><th>fidelity</th><th>flicker<br>vs lanczos</th></tr></thead>'
                          '<tbody>%s</tbody></table></div>%s%s' % ("".join(v4rows), note("up:video_x4"), fourk_crops(vr)))
    body = ('<h1>Image and video upscaling: SeedVR2, RelayVSR, Kandinsky SR 2.0, PiD 1.5, ESRGAN</h1><p class="lede">%s</p>'
            '<h2>Stills</h2>%s%s%s%s<h2>Video (x2)</h2>%s%s%s%s<h2>Stills, image by image</h2>%s'
            % (note("up:lede"), summary(4, base), summary(2, base), note("up:verdict"),
               style and ('<h2>Style stills: anime, surreal, fantasy, sci-fi</h2>%s%s%s'
                          % (summary(4, style, "style stills"), summary(2, style, "style stills"), note("up:style_verdict"))) or "",
               vtable, note("up:video_verdict"), v4table or "", "".join(vsecs), "".join(secs)))
    page("Image Upscaling", body, "upscale.html")


# ---------------------------------------------------------------- LongCat avatar
LC_RUNS = [("smoke_1seg", "1 segment · cold", "audio_strength 1.0 · includes model load"),
           ("warm_1seg", "1 segment · warm", "audio_strength 1.0 · same seed as above"),
           ("nogain_1seg", "1 segment · audio off (control)", "audio_strength 0.0"),
           ("long_5seg", "5 segments · 16.5 s", "audio_strength 1.0 · segments chained, 13-frame overlap")]


def longcat():
    d = os.path.join(NM, "longcat")
    r = {x["run"]: x for x in json.load(open(os.path.join(d, "results.json")))}
    r.setdefault("smoke_1seg", {"exec_s": 74.3, "peak_vram_mib": 28000,
                                "outputs": [os.path.join(lane(1, env=False)[1], "longcat", "smoke_1seg_00001_.mp4")]})
    ins = ('<div class="grid inputs" style="--cols:4"><figure style="margin:0"><img src="%s" alt=""><figcaption class="sub">'
           'reference still (H3-Image)</figcaption></figure><figure style="margin:0"><audio controls src="%s" style="width:100%%"></audio>'
           '<figcaption class="sub">speech: JFK, Rice University 1962 (public domain), 16.5 s</figcaption></figure></div>'
           % (link(os.path.join(d, "inputs", "portrait_old_man_576x768.png"), "in/longcat_portrait.png"),
              link(os.path.join(d, "inputs", "jfk_16.52s.wav"), "in/longcat_jfk.wav")))
    cols = []
    for k, name, sub in LC_RUNS:
        v = r.get(k)
        if not v:
            continue
        cols.append('<div class="clip"><h3>%s</h3><p class="sub">%s</p><video src="%s" controls loop playsinline preload="metadata"></video>'
                    '<ul><li><b>%s</b> · %s</li></ul></div>'
                    % (name, sub, link(v["outputs"][0], "v/lc/%s.mp4" % k), fmt_s(v["exec_s"]), gib(v["peak_vram_mib"])))
    body = ('<h1>LongCat-Video-Avatar 1.6: still + speech → talking video</h1><p class="lede">%s</p>%s%s'
            '<section><h2>Runs <code>576×768 · 25 fps · 8 steps (DMD + OPSD LoRAs)</code></h2><p class="sub">Videos have sound: '
            'unmute to judge lip sync.</p><div class="grid" style="--cols:4">%s</div></section>'
            % (note("lc:lede"), ins, note("lc:verdict"), "".join(cols)))
    sf = os.path.join(d, "sing_results.jsonl")
    if os.path.exists(sf):
        sr = {x["run"]: x for x in map(json.loads, open(sf))}
        ins = "".join('<figure style="margin:0">%s<figcaption class="sub">%s</figcaption></figure>' % (h, cap) for h, cap in (
            ('<img src="%s" alt="">' % link(os.path.join(d, "inputs", "singer_576x768.png"), "in/longcat_singer.png"),
             "reference still (MiniMax-H3-Image)"),
            ('<audio controls src="%s" style="width:100%%"></audio>' % link(os.path.join(d, "inputs", "come_home_s7_full.m4a"), "in/come_home_s7.m4a"),
             "YuE2 song, full 75 s (seed 7) · the runs use 3.0–29.1 s"),
            ('<audio controls src="%s" style="width:100%%"></audio>' % link(os.path.join(d, "inputs", "come_home_s21_full.m4a"), "in/come_home_s21.m4a"),
             "same lyrics and style, seed 21 (not used)"),
            ('<audio controls src="%s" style="width:100%%"></audio>' % link(os.path.join(d, "inputs", "vocals_26s.wav"), "in/come_home_s7_vocals_26s.wav"),
             "htdemucs vocal stem of the 26 s window")))
        lyr = html.escape(open(os.path.join(d, "inputs", "lyrics.txt")).read())
        sty = html.escape(open(os.path.join(d, "inputs", "style.txt")).read())
        cols = []
        for k, name, sub, key in (("sing_fullmix", "Driven by the full mix", "unprocessed YuE2 song in, same song out", "outputs"),
                                  ("sing_vocals", "Driven by the vocal stem", "htdemucs vocals in; video has the stem only", "outputs"),
                                  ("sing_vocals", "Vocal-stem driven, original mix restored", "same video as left, full song muxed back", "remixed")):
            v = sr.get(k)
            if not v:
                continue
            src = v[key][0] if key == "outputs" else v[key]
            cols.append('<div class="clip"><h3>%s</h3><p class="sub">%s</p><video src="%s" controls loop playsinline preload="metadata"></video>'
                        '<ul><li><b>%s</b> · %s</li></ul></div>'
                        % (name, sub, link(src, "v/lc/%s.mp4" % os.path.basename(src)[:-4]), fmt_s(v["exec_s"]), gib(v["peak_vram_mib"])))
        body += ('<section id="singing"><h2>Singing: a YuE2 song <code>8 segments · 653 frames · 26.1 s</code></h2>%s'
                 '<div class="grid inputs" style="--cols:4">%s</div><details><summary class="sub">lyrics and style prompt</summary>'
                 '<pre>%s\n\n%s</pre></details><div class="grid" style="--cols:3;margin-top:12px">%s</div></section>'
                 % (note("lc:sing"), ins, sty, lyr, "".join(cols)))
    page("LongCat Avatar", body, "longcat.html")


# ---------------------------------------------------------------- 3D
MV_JS = '<script type="module" src="https://cdn.jsdelivr.net/npm/@google/model-viewer@3.5.0/dist/model-viewer.min.js"></script>'
MV_CSS = """
model-viewer { width:100%; height:420px; background:radial-gradient(#3a3d42,#17181a); border-radius:6px; display:block;
  --poster-color:transparent }
model-viewer .load { position:absolute; inset:0; margin:auto; width:max-content; height:max-content; padding:8px 14px;
  border-radius:6px; border:1px solid var(--line); background:var(--card); color:var(--ink); cursor:pointer; font:inherit }
.files { font-size:13px; margin:6px 0 0 } .files a { margin-right:10px }
"""
TD = [  # id, title, kind, inputs, glbs [(file prefix, caption)], videos, images, note
    ("pixal3d", "Pixal3D → TRELLIS.2 → remesh / decimate / UV / PBR bake", "image → game-ready textured mesh",
     ["viking_wolf_rune_axe.png"], [("pixal3d", "final: 700 k faces, base colour + metal/rough 4K, normal 2K, AO 1K")],
     [], [("pixal3d_basecolor", "baked base colour atlas"), ("pixal3d_uv", "UV charts")]),
    ("ultratex", "UltraTex retexture (FLUX.2 Klein 9B + UltraTex LoRAs)", "mesh + reference → painted PBR texture",
     ["viking_wolf_rune_axe.png"], [("ultratex", "UltraTex: painted albedo + metal/rough, 200 k faces"),
                                    ("ultratex_voxelbake", "same mesh, TRELLIS voxel bake (for comparison)")],
     [], [("ultratex_albedo_views", "painted albedo views (6)"), ("ultratex_mr_views", "metal/rough views (6)"),
          ("ultratex_basecolor", "UltraTex atlas"), ("ultratex_voxelbake_basecolor", "voxel-bake atlas")]),
    ("trellis2", "TRELLIS.2 (its own structure model)", "image → game-ready textured mesh",
     ["viking_wolf_rune_axe.png"], [("trellis2", "700 k faces, full PBR")], [], [("trellis2_basecolor", "base colour atlas")]),
    ("pixal3d_mv", "Pixal3D multiview", "4-view character sheet → textured mesh",
     ["character_turnaround_4view_sheet.png"], [("pixal3d_mv", "700 k faces, full PBR")], [],
     [("pixal3d_mv_basecolor", "base colour atlas")]),
    ("sam3d_body", "SAM 3D Body", "video → rigged, animated body (GLB) + BVH mocap",
     ["woman_holding_water_glass.mp4"], [("sam3d_body_rig", "127 joints, 72 face morphs, 150 keyframes (plays automatically)")],
     [("sam3d_body_overlay", "fitted mesh over the source")], []),
    ("idol", "Idol (TripoSplat fine-tune)", "image → gaussian splat",
     ["polar_bear_bass_player.png"], [("idol_mesh", "SplatToMesh, vertex colour, 897 k faces")],
     [("idol_turntable", "splat turntable (RenderSplat)")], []),
    ("triposplat", "TripoSplat", "image → gaussian splat",
     ["polar_bear_bass_player.png"], [("triposplat_mesh", "SplatToMesh, vertex colour, 821 k faces")],
     [("triposplat_turntable", "splat turntable (RenderSplat)")], []),
    ("hunyuan", "Hunyuan3D 2.0 / 2.1", "image or views → untextured mesh",
     ["3d_hunyuan3d-v2.1_input_image.png", "3d_hunyuan3d_image_to_model_input_image.png",
      "3d_hunyuan3d_multiview_to_model_front_image.png", "3d_hunyuan3d_multiview_to_model_turbo_front_view.png"],
     [("hunyuan3d_2.1", "2.1 · single image · 411 k faces"), ("hunyuan3d_2.0", "2.0 · single image · 351 k faces"),
      ("hunyuan3d_2.0_mv", "2.0 MV · 4 views · 164 k faces"), ("hunyuan3d_2.0_mv_turbo", "2.0 MV turbo · 2 views · 285 k faces")],
     [], []),
    ("moge", "MoGe-2 scene reconstruction", "photo / 360° panorama → textured scene mesh",
     ["modern_living_room.png", "lego_street_panorama.png"],
     [("moge_room", "perspective photo · 8.2 M faces"), ("moge_pano", "equirect panorama · 4.0 M faces")],
     [], [("moge_room_depth_colored", "depth"), ("moge_room_normal_opengl", "normals")]),
]


TD_RUNS = {"sam3d_body": ["sam3d_body", "sam3d_body_bvh"], "moge": ["moge_perspective", "moge_panorama"],
           "hunyuan": ["hunyuan3d_2.1", "hunyuan3d_2.0", "hunyuan3d_2.0_mv", "hunyuan3d_2.0_mv_turbo"]}


def threed():
    d = os.path.join(NM, "3d")
    out = os.path.join(OUTPUT, "3d", "bench")
    r = json.load(open(os.path.join(d, "results.json")))

    def latest(prefix, ext):
        fs = sorted(f for f in os.listdir(out) if re.fullmatch(re.escape(prefix) + r"_\d{5}_\." + ext, f))
        return os.path.join(out, fs[-1]) if fs else None

    def viewer(path, cap, anim):
        rel = link(path, "3d/" + os.path.basename(path))
        mb = os.path.getsize(path) / 1e6
        big = mb > 40
        return ('<div class="clip"><h3>%s</h3><model-viewer src="%s" camera-controls touch-action="pan-y" shadow-intensity="0.6" '
                'exposure="1.1" environment-image="neutral"%s%s>%s</model-viewer><p class="files"><a href="%s" download>GLB · %.0f MB</a></p></div>'
                % (html.escape(cap), rel, " autoplay" if anim else "", ' reveal="manual"' if big else ' loading="lazy"',
                   '<button slot="poster" class="load" onclick="this.closest(\'model-viewer\').dismissPoster()">'
                   'Load %.0f MB model</button>' % mb if big else "", rel, mb))

    rows, secs = [], []
    for sid, title, kind, ins, glbs, vids, imgs in TD:
        runs = [k for k in TD_RUNS.get(sid, [sid]) if k in r]
        for k in runs:
            v = r[k]
            rows.append('<tr><th><a href="#%s">%s</a></th><td>%s</td><td class="n">%s</td><td class="n">%s</td></tr>'
                        % (sid, k, kind, fmt_s(v["exec_s"]), gib(v["peak_vram_mib"])))
        inputs = []
        for f in ins:
            p = os.path.join(d, "inputs", f)
            rel = link(p, "in/3d/" + f)
            inputs.append('<figure style="margin:0">%s<figcaption class="sub">input</figcaption></figure>'
                          % ('<video src="%s" controls loop muted playsinline preload="metadata"></video>' % rel if f.endswith(".mp4")
                             else '<img src="%s" loading="lazy" alt="">' % web_jpg(p, "img/3d/in_%s.jpg" % f.rsplit(".", 1)[0], 1200)))
        mv = "".join(viewer(latest(g, "glb"), cap, sid == "sam3d_body") for g, cap in glbs if latest(g, "glb"))
        media = []
        for v, cap in vids:
            p = latest(v, "mp4")
            if p:
                media.append('<div class="clip"><h3>%s</h3><video src="%s" controls loop muted playsinline preload="metadata"></video></div>'
                             % (cap, link(p, "v/3d/" + os.path.basename(p))))
        for im, cap in imgs:
            fs = sorted(f for f in os.listdir(out) if re.fullmatch(re.escape(im) + r"_\d{5}_\.png", f))
            for f in fs:
                p = os.path.join(out, f)
                media.append('<div class="clip"><h3>%s</h3><a href="%s"><img src="%s" loading="lazy" alt=""></a></div>'
                             % (cap if len(fs) == 1 else "%s · %s" % (cap, f[-10:-5]), link(p, "png/3d/" + f),
                                web_jpg(p, "img/3d/%s.jpg" % f[:-4], 2048, 3)))
        extra = []
        for ext, lab in (("spz", "gaussian splat .spz"), ("bvh", "BVH mocap")):
            for g in (sid + "_splat", sid + "_bvh"):
                p = latest(g, ext)
                if p:
                    extra.append('<a href="%s" download>%s · %.1f MB</a>' % (link(p, "3d/" + os.path.basename(p)), lab, os.path.getsize(p) / 1e6))
        secs.append('<section id="%s"><span class="kind sub">%s</span><h2>%s</h2>%s<div class="grid inputs" style="--cols:6">%s</div>'
                    '<div class="grid no-lightbox" style="--cols:2;margin-top:12px">%s</div>%s%s</section>'
                    % (sid, kind, title, note("3d:" + sid) and '<p class="verdict">%s</p>' % note("3d:" + sid), "".join(inputs), mv,
                       '<p class="files">%s</p>' % " ".join(extra) if extra else "",
                       '<div class="grid auto" style="margin-top:12px">%s</div>' % "".join(media) if media else ""))
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>run</th><th>what</th><th>time</th><th>peak VRAM</th></tr></thead>'
             '<tbody>%s</tbody></table></div>' % "".join(rows))
    body = ('<h1>3D asset generation in ComfyUI 0.45.0 and 0.48.0</h1><p class="lede">%s</p>%s%s%s%s'
            % (note("3d:lede"), table, note("3d:verdict"), "".join(secs), gen_m048.direct3d_section()))
    page("3D Generation", body, "3d.html", css=CSS + MV_CSS, head_extra=MV_JS)


# ---------------------------------------------------------------- earlier static studies
LEGACY = {  # page -> (source site dir, asset prefix, title)
    "klein3.html": ("klein3-compare", "klein3", "FLUX.3 Klein Precisions"),
    "solh3.html": ("sol-h3-compare", "solh3", "Sol-H3 Comparison"),
}


def legacy(path):
    """Fold one of the earlier self-contained studies into the site: assets under
    <prefix>/, its own styles and scripts kept, the site nav and viewer added."""
    src_dir, prefix, title = LEGACY[path]
    src = os.path.join(OUTPUT, src_dir)
    s = open(os.path.join(src, "index.html")).read()
    for d in os.listdir(src):
        if os.path.isdir(os.path.join(src, d)):
            for f in os.listdir(os.path.join(src, d)):
                link(os.path.join(src, d, f), os.path.join(prefix, d, f))
    for f in os.listdir(src):
        if f.endswith(".json"):
            link(os.path.join(src, f), os.path.join(prefix, f))
    css = "\n".join(re.findall(r"<style>(.*?)</style>", s, re.S))
    body = re.search(r"<main>(.*?)</main>", s, re.S).group(1)
    scripts = "".join(re.findall(r"<script>.*?</script>", s, re.S))
    dirs = "|".join(re.escape(d) for d in os.listdir(src) if os.path.isdir(os.path.join(src, d)))
    body = re.sub(r'((?:src|href|poster)=")(%s)/' % dirs, r"\1%s/\2/" % prefix, body)
    page(title, body, path, css=css, tail=scripts)


def poster(video_rel, t=2.5):
    """A JPEG frame of a site video, for the overview cards."""
    src = os.path.join(SITE, video_rel)
    rel = os.path.join("img", "posters", video_rel.replace("/", "_").rsplit(".", 1)[0] + ".jpg")
    dst = os.path.join(SITE, rel)
    if os.path.exists(src) and (not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst)):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        ffmpeg("-ss", str(t), "-i", src, "-frames:v", "1", "-vf", "scale=480:-2", "-q:v", "4", dst)
    return rel


def thumbs(paths):
    paths = [poster(p) if p.endswith(".mp4") else p for p in paths]
    return '<div class="thumbs">%s</div>' % "".join(
        '<img src="%s" loading="lazy" alt="">' % p for p in paths if os.path.exists(os.path.join(SITE, p)))


# ---------------------------------------------------------------- index
def index(ph, m048=()):
    h3 = {k: v for k, v in ph.items() if k.startswith("h3img")}
    cards = [
        ("ph3.html", "Text to image", "P-H3-Image &amp; MiniMax-H3-Image vs FLUX.3 Klein / Z-Image Turbo / Krea-2 Turbo",
         note("idx:ph") + (note("idx:h3i") if h3 else ""),
         ["img/ph3/neon_alley_rain_h3img_16mp.jpg" if h3 else "img/ph3/neon_alley_rain_ph3_8mp.jpg",
          "img/ph3/street_portrait_krea2.jpg", "img/ph3/art_deco_poster_ph3_8mp.jpg", "img/ph3/anime_cel_klein.jpg"]),
        ("klein3.html", "Text to image · precision", "FLUX.3 Klein: BF16 vs int8 vs NVFP4", note("idx:klein3"),
         ["klein3/img/street_portrait_bf16.jpg", "klein3/img/street_portrait_int8.jpg",
          "klein3/img/street_portrait_nvfp4.jpg", "klein3/img/anime_cel_int8.jpg"]),
        ("h3prec.html", "Text / image to video · checkpoints", "MiniMax-H3: original bf16 vs pruned vs int8_convrot", note("idx:h3p"),
         ["v/h3p/wok_h3_bf16.mp4", "v/h3p/wok_h3.mp4", "v/h3p/fox_h3_bf16.mp4", "v/h3p/fox_h3.mp4"]),
        ("hyperflow.html", "Text / image to video", "HyperFlow H3 Flash vs MiniMax-H3", note("idx:hf"),
         ["v/hf/fox_h3.mp4", "v/hf/fox_flash6.mp4", "v/hf/wok_h3.mp4", "v/hf/wok_flash6.mp4"]),
        ("pih3.html", "Text / image to video", "pi-H3: MiniMax-H3 in 2–4 steps", note("idx:pi"),
         ["v/pi/fox_h3.mp4", "v/pi/fox_pi4.mp4", "v/pi/wok_h3.mp4", "v/pi/wok_pi2.mp4"]),
        ("solh3.html", "Text / image to video · speed-up", "Sol-H3 runtime and SOL attention on MiniMax-H3",
         note("idx:solh3"),
         ["solh3/v/people_dialogue_off.mp4", "solh3/v/people_dialogue_sol.mp4",
          "solh3/v/people_i2v_off.mp4", "solh3/v/people_i2v_sol.mp4"]),
        ("regen2k.html", "Video to 2K · regeneration", "Open-H3-Regenerate-2K: H3 drafts regenerated at 2560×1440", note("idx:rg"),
         ["v/rg/h3_hd_fox_draft_crop.mp4", "v/rg/h3_hd_fox_regen_crop.mp4", "v/rg/h3_hd_wok_draft_crop.mp4", "v/rg/h3_hd_wok_regen_crop.mp4"]),
        ("relayvsr.html", "Video upscaling", "RelayVSR upscaling of H3 / Flash clips", note("idx:vsr"),
         ["v/vsr/fox_flash_src_crop.mp4", "v/vsr/fox_flash_esrgan_crop.mp4",
          "v/vsr/fox_flash_relayvsr_crop.mp4", "v/vsr/crosswalk_h3_relayvsr_crop.mp4"]),
        ("upscale.html", "Image + video upscaling", "SeedVR2 / RelayVSR / Kandinsky ImageSR 2.0 / PiD 1.5 / ESRGAN on stills; SeedVR2 vs RelayVSR vs Kandinsky VSR 2.0 on video",
         note("idx:up"), ["img/up/x4_h3_street_portrait_gt.jpg", "img/up/x4_h3_street_portrait_relayvsr.jpg",
                          "img/up/x4_h3_street_portrait_seedvr2_7b_sharp.jpg", "img/up/x4_h3_street_portrait_pid_flux1_4step.jpg"]),
        ("longcat.html", "Still + speech to video", "LongCat-Video-Avatar 1.6", note("idx:lc"),
         ["in/longcat_portrait.png", "v/lc/long_5seg.mp4", "v/lc/warm_1seg.mp4", "v/lc/nogain_1seg.mp4"]),
        ("3d.html", "Image / video to 3D", "Pixal3D, TRELLIS.2, UltraTex, Idol, TripoSplat, Hunyuan3D, MoGe-2, SAM 3D Body",
         note("idx:3d"), ["img/3d/ultratex_albedo_views_00001_.jpg", "v/3d/idol_turntable_00001_.mp4",
                          "v/3d/sam3d_body_overlay_00001_.mp4", "img/3d/moge_room_normal_opengl_00001_.jpg"]),
    ]
    new = {
        "ideogram46.html": ("Text to image · edits", "Ideogram 4.6 (dev): Magic Prompt, JSON captions, palettes, edit chains", note("idx:ideo"),
                            ["m048/img/ideo_int8_mp_poster.jpg", "m048/img/ideo_int8_mp_menu.jpg", "m048/img/ideo_chain_e4_lettering.jpg",
                             "m048/img/ideo_pal_pink_sage.jpg"]),
        "ming.html": ("Design · layer decomposition", "Ming-Image: design generation and RGBA layer decomposition", note("idx:ming"),
                      ["m048/layers/0.2_xmas_0.webp", "m048/layers/0.2_xmas_1.webp", "m048/img/ming_t2i_0.2_espresso.jpg",
                       "m048/img/ming_t2i_0.2_rgba_sticker.webp"]),
        "birefnet.html": ("Background removal", "BiRefNet v1 vs the four BiRefNet-v2 models", note("idx:brn"),
                          ["m048/img/brn_curly_hair_v2_lite_1024.webp", "m048/img/brn_curly_hair_v2_dis5k_1024.webp",
                           "m048/img/brn_bicycle_v2_dis5k_1024.webp", "m048/img/brn_gecko_v2_cod_1024.webp"]),
        "pan2.html": ("World-model video", "PAN2 and FastPAN2 from structured world-state captions", note("idx:pan2"),
                      ["m048/v/pan2_fast_kitchen_water.mp4", "m048/v/pan2_full_kitchen_water.mp4", "m048/v/pan2_fast_dominoes.mp4",
                       "m048/v/pan2_full_plaza_walk.mp4"]),
        "tatami.html": ("Texture → PBR materials", "Comfy Tatami: basecolor, normal, height, roughness and AO from one texture, with a live 3D viewer",
                        note("idx:tatami"), ["tatami/img/scifi_panels_thumb.jpg", "tatami/img/scifi_panels_normal.jpg",
                                             "tatami/img/dragon_scales_thumb.jpg", "tatami/img/dragon_scales_height.jpg"]),
        "wananimate2.html": ("Character animation", "Wan-Animate-2: LoRA vs distilled", note("idx:wan"),
                             ["m048/v/wan_lora_mech_girl.mp4", "m048/v/wan_distill_doll.mp4", "m048/v/wan_lora_raincoat_girl.mp4",
                              "m048/v/wan_distill_suit_man.mp4"]),
    }
    cards = [(h,) + new[h] for h in ("tatami.html", "ideogram46.html", "ming.html", "birefnet.html", "pan2.html", "wananimate2.html") if h in m048] + cards
    if "pfp.html" in m048 and PFP_CARD:
        cards.insert(0, PFP_CARD)
    body = ('<h1>New Models on RTX PRO 6000 Blackwell</h1><p class="lede">%s</p><div class="cards">%s</div>'
            '<section><h2>How to read these pages</h2>%s</section><section><h2>Setup</h2>%s</section>'
            % (note("idx:lede"),
               "".join('<section><span class="kind">%s</span><h2><a href="%s">%s</a></h2>%s%s'
                       '<p><a class="go" href="%s">Open the comparison &rarr;</a></p></section>'
                       % (kind, href, t, desc, thumbs(th), href) for href, kind, t, desc, th in cards),
               note("idx:howto"), note("idx:setup")))
    page("New Models on RTX PRO 6000 Blackwell", body, "index.html")


if __name__ == "__main__":
    os.makedirs(SITE, exist_ok=True)
    assets()
    if os.path.exists(H3P_RES):
        h3prec()
    hyperflow()
    if os.path.exists(os.path.join(NM, "pih3", "results.json")):
        pih3()
    ph = ph3()
    if os.path.exists(os.path.join(NM, "relayvsr", "results.json")):
        relayvsr()
    for p in LEGACY:
        if os.path.exists(os.path.join(OUTPUT, LEGACY[p][0], "index.html")):
            legacy(p)
    import gen_m048  # ComfyUI 0.48.0 round; its pages, and the Direct3D-V3 section threed() adds
    M048 = gen_m048.build(sys.modules[__name__])
    import gen_tatami  # ComfyUI 0.49.2: Comfy Tatami
    M048 += gen_tatami.build(sys.modules[__name__])
    import gen_pfp  # profile-picture chooser (workflows/pfp)
    M048 += gen_pfp.build(sys.modules[__name__])
    for fn, res in ((regen2k, "regen2k/results.json"), (upscale, "upscale/upscale_results.json"), (longcat, "longcat/results.json"), (threed, "3d/results.json")):
        if os.path.exists(os.path.join(NM, res)):
            fn()
    index(ph, M048)
