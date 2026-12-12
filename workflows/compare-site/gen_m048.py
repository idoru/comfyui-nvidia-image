"""Pages for the ComfyUI 0.48.0 model round: Ideogram 4.6, BiRefNet-v2, Ming-Image (design +
layers), PAN2 / FastPAN2, Wan-Animate-2 and the Direct3D-V3 section of 3d.html.

Called from gen_site.py, whose helpers it uses (S = the gen_site module). Results come from
<output>/newmodels/m048/<suite>.json, written by workflows/run.py from the suites.py of
ideogram-4.6, birefnet-v2, ming-image, pan2, wan-animate-2, 3d and p-h3-image.
"""
import html
import json
import os
import re
import shutil

E = html.escape
S = None  # gen_site, set by build()
M = None  # output/newmodels/m048


def mod(name):
    """The job definitions the results came from: "suites" (the round's suites.py modules, merged)
    or "captions" (PAN2's)."""
    import types
    import jobs
    if name == "captions":
        return jobs.load("pan2", "captions")
    ns = types.SimpleNamespace()
    for fam in ("ideogram-4.6", "ming-image", "wan-animate-2"):
        for k, v in vars(jobs.load(fam, "suites")).items():
            if not k.startswith("__"):
                setattr(ns, k, v)
    return ns


def inp(name):
    """A checked-in or fetched input of one of the round's suites (by file name)."""
    import glob
    for pat in ("*/assets/%s", "*/assets/fetched/%s"):
        hits = glob.glob(os.path.join(S.REPO, "workflows", pat % name))
        if hits:
            return hits[0]
    return os.path.join(S.REPO, "input", "newmodels048", name)  # where they lived before the split


def R(suite):
    p = os.path.join(M, suite + ".json")
    return {k: v for k, v in json.load(open(p)).items() if v.get("status") == "success"} if os.path.exists(p) else {}


def host(p):
    """Results hold absolute host paths; the repo may be checked out elsewhere."""
    i = p.find("/output")
    return os.path.join(S.REPO, p[i + 1:]) if i >= 0 else p


def first(v, match=None, ext=None):
    """The job's first output (optionally containing `match` / ending in `ext`), skipping the pre-Snapback
    "<prefix>_raw_NNNNN_" copies Ideogram edits also save."""
    xs = sorted(host(p) for p in v["outputs"] if (match is None or match in os.path.basename(p)) and (ext is None or p.endswith(ext))
                and not re.search(r"_raw_\d{5}_\.", os.path.basename(p)))
    return xs[0] if xs else None


def webp(src, dst_rel, max_side=1600, q=86):
    """Alpha-preserving thumbnail (the JPEG path would flatten cutouts onto black)."""
    dst = os.path.join(S.SITE, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
        S.ffmpeg("-i", src, "-vf", "scale='if(gt(iw,ih),min(%d,iw),-2)':'if(gt(iw,ih),-2,min(%d,ih))':flags=lanczos"
                 % (max_side, max_side), "-c:v", "libwebp", "-quality", str(q), dst)
    return dst_rel


def card(src, title, lines=(), dst=None, alpha=False, max_side=1400, cls="clip"):
    if not src:
        return '<div class="%s"><h3>%s</h3><p class="sub">not run</p></div>' % (cls, E(title))
    base = dst or os.path.basename(src).rsplit(".", 1)[0]
    thumb = webp(src, "m048/img/%s.webp" % base, max_side) if alpha else S.web_jpg(src, "m048/img/%s.jpg" % base, max_side)
    full = S.link(src, "m048/png/" + os.path.basename(src) if not dst else "m048/png/%s.png" % base)
    return ('<div class="%s%s"><h3>%s</h3><a href="%s"><img src="%s" loading="lazy" alt="%s"></a>%s</div>'
            % (cls, " alpha" if alpha else "", E(title), full, thumb, E(title),
               "<ul>%s</ul>" % "".join("<li>%s</li>" % l for l in lines) if lines else ""))


def vcard(src, title, lines=(), dst=None):
    if not src:
        return '<div class="clip"><h3>%s</h3><p class="sub">not run</p></div>' % E(title)
    rel = S.link(src, "m048/v/" + (dst or os.path.basename(src)))
    return ('<div class="clip"><h3>%s</h3><video src="%s" controls loop muted playsinline preload="metadata"></video>%s</div>'
            % (E(title), rel, "<ul>%s</ul>" % "".join("<li>%s</li>" % l for l in lines) if lines else ""))


def t(v):
    return "<b>%s</b> · peak %s" % (S.fmt_s(v["exec_s"]), S.gib(v["peak_vram_mib"]))


def note(k):
    n = S.note("m048:" + k)
    return '<div class="verdict">%s</div>' % n if n else ""


def caption_of(v):
    for o in v.get("node_outputs", {}).values():
        if "text" in o:
            return o["text"][0]
    return None


def pretty(js):
    try:
        return json.dumps(json.loads(js), indent=1, ensure_ascii=False)
    except (TypeError, ValueError):
        return js


CSS = """
.alpha img, .lv-bg-checker, .lv-thumb.lv-bg-checker { background:repeating-conic-gradient(#c8c8c8 0 25%, #f4f4f4 0 50%) 0 0/16px 16px !important }
.lv-bg-white { background:#fff !important } .lv-bg-black { background:#000 !important }
.swatch { display:inline-block; width:14px; height:14px; border-radius:3px; vertical-align:-2px; margin-right:2px; border:1px solid var(--line) }
.chain { grid-template-columns:repeat(auto-fill,minmax(260px,1fr)) }
.chain .clip ul li:first-child { font-style:italic }
pre.cap { max-height:420px; overflow:auto }
.lv { margin-top:10px }
.lv-bar { display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center; margin:0 0 10px }
.lv-ctl { display:inline-flex; gap:6px; align-items:center } .lv-lab { font-size:12px; color:var(--mute) }
.lv-seg { display:inline-flex; border:1px solid var(--line); border-radius:6px; overflow:hidden }
.lv-seg button { font:inherit; font-size:13px; padding:4px 10px; border:0; background:var(--card); color:var(--ink); cursor:pointer }
.lv-seg button + button { border-left:1px solid var(--line) }
.lv-seg button[aria-pressed=true] { background:var(--accent); color:#fff }
.lv-main { display:grid; grid-template-columns:minmax(0,3fr) minmax(260px,2fr); gap:16px; align-items:start }
@media (max-width:900px) { .lv-main { grid-template-columns:1fr } }
.lv-stage { border-radius:8px; padding:12px; min-height:200px }
.lv-pile { position:relative; width:100%; max-height:78vh; margin:auto; transition:transform .5s }
.lv-pile img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; transition:transform .5s, opacity .25s; background:none !important; border-radius:0 }
.lv-pile img.off { opacity:0 } .lv-pile img.dim { opacity:.12 } .lv-pile img.solo { opacity:1 }
.lv-exploded { perspective:2200px; padding:40px 12px 40px; overflow:hidden }
.lv-exploded .lv-pile { transform-style:preserve-3d; transform:translateY(12%) rotateX(58deg) rotateZ(-28deg) scale(.62) }
.lv-exploded .lv-pile img { transform:translateZ(calc(var(--z) * 560px / var(--n))); outline:1px solid rgba(127,127,127,.6) }
.lv-exploded .lv-pile img.off { opacity:.08 }
.lv-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(150px,1fr)); gap:10px }
.lv-grid figure { margin:0 } .lv-tile { background:repeating-conic-gradient(#c8c8c8 0 25%, #f4f4f4 0 50%) 0 0/12px 12px; border-radius:5px; overflow:hidden }
.lv-grid.lv-bg-white .lv-tile { background:#fff } .lv-grid.lv-bg-black .lv-tile { background:#000 }
.lv-tile img { width:100%; height:100%; object-fit:contain; display:block; background:none !important }
.lv-grid.lv-stage { background:none !important; padding:0 }
.lv-cmp { position:relative; width:100%; --split:50% }
.lv-cmp img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; background:none !important; border-radius:0 }
.lv-cmp-b { position:absolute; inset:0; z-index:0 }
.lv-cmp-a { position:absolute; inset:0; z-index:1; clip-path:inset(0 calc(100% - var(--split)) 0 0) }
.lv-cmp-line { position:absolute; top:0; bottom:0; left:var(--split); z-index:2; border-left:2px solid #fff; box-shadow:0 0 3px #000 }
.lv-tag { position:absolute; z-index:3; top:6px; font-size:12px; padding:2px 6px; border-radius:4px; background:rgba(0,0,0,.6); color:#fff }
.lv-tag-a { left:6px } .lv-tag-b { right:6px }
.lv-stage input[type=range] { width:100%; margin-top:8px }
.lv-list { list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:4px; max-height:78vh; overflow:auto }
.lv-list li { border:1px solid var(--line); border-radius:6px; padding:4px 6px; font-size:13px; line-height:1.3 }
.lv-list li.solo { border-color:var(--accent) }
.lv-list label { display:grid; grid-template-columns:auto 56px 1fr; gap:8px; align-items:center; cursor:pointer }
.lv-thumb { width:56px; height:56px; border-radius:4px; overflow:hidden; display:block }
.lv-thumb img { width:100%; height:100%; object-fit:contain; display:block; background:none !important; border-radius:0 }
.lv-stats { margin:8px 0 0 }
"""


# ============================================================ Ideogram 4.6
IDEO_CFG = [("int8_raw", "int8 · Magic Prompt off", "your prompt verbatim"),
            ("int8_mp", "int8 · Magic Prompt on", "qwen3-vl 8B + Magic Prompt LoRA writes the JSON caption"),
            ("bf16_mp_cap", "bf16 · same caption", "bf16 weights rendering the int8 run's caption")]


def ideogram46():
    r = R("ideogram")
    if not r:
        return False
    sm = mod("suites")
    secs = []
    rows = []
    for cfg, name, sub in IDEO_CFG:
        xs = [v for v in r.values() if v.get("config") == cfg]
        if xs:
            rows.append('<tr><th>%s<br><span class="sub">%s</span></th><td class="n">%d</td><td class="n">%s</td><td class="n">%s</td></tr>'
                        % (name, sub, len(xs), S.fmt_s(sum(x["exec_s"] for x in xs) / len(xs)), S.gib(max(x["peak_vram_mib"] for x in xs))))
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>configuration</th><th>images</th><th>mean time</th><th>peak VRAM (whole GPU)</th>'
             '</tr></thead><tbody>%s</tbody></table></div>' % "".join(rows))
    for n in ("poster", "fisherman", "menu", "product"):
        p = sm.IDEO_T2I[n]
        cols = [card(first(r[k]) if (k := "ideo/%s/%s" % (cfg, n)) in r else None, name, [t(r[k])] if k in r else [],
                     dst="ideo_%s_%s" % (cfg, n)) for cfg, name, _ in IDEO_CFG]
        cap = caption_of(r.get("ideo/int8_mp/" + n, {}))
        secs.append('<section id="%s"><h2>%s <code>%d×%d</code></h2>%s<details><summary class="sub">prompt</summary><pre>%s</pre></details>'
                    '%s<div class="grid" style="--cols:3">%s</div></section>'
                    % (n, n, p["w"], p["h"], note("ideo:" + n), E(p["prompt"]),
                       '<details><summary class="sub">caption Magic Prompt wrote (rendered by the int8 and bf16 columns)</summary>'
                       '<pre class="cap">%s</pre></details>' % E(pretty(cap)) if cap else "", "".join(cols)))
    # palette
    pals = [("none", None)] + list(sm.PALETTES.items())
    pcols = []
    for pal, colors in pals:
        k = "ideo/palette/" + pal
        sw = "".join('<span class="swatch" style="background:%s" title="%s"></span>' % (c, c) for c in colors) if colors else "no color_palette"
        pcols.append(card(first(r[k]) if k in r else None, "palette: " + pal.replace("_", " "), [sw, t(r[k])] if k in r else [sw], dst="ideo_pal_" + pal))
    secs.append('<section id="palette"><h2>Steering with <code>color_palette</code></h2>%s<p class="sub">The product caption Magic Prompt wrote, '
                'with one <code>style_description</code> inserted (key order as the prompting guide requires); only its '
                '<code>color_palette</code> differs between the three images. Same seed.</p><div class="grid" style="--cols:3">%s</div></section>'
                % (note("ideo:palette"), "".join(pcols)))
    # chain
    ch = [card(first(r["ideo/int8_mp/fisherman"]) if "ideo/int8_mp/fisherman" in r else None, "0 · start", ["text to image"], dst="ideo_chain_0")]
    for i, (k, instr) in enumerate(sm.IDEO_CHAIN, 1):
        v = r.get("ideo/chain/" + k)
        ch.append(card(first(v) if v else None, "%d · %s" % (i, k.replace("_", " ")), [E(instr)] + ([t(v)] if v else []), dst="ideo_chain_" + k))
    secs.append('<section id="chain"><h2>Five edits in a row</h2>%s<p class="sub">Each step feeds the previous output back as the '
                'reference image (<code>ReferenceMultiLatent</code> + <code>Ideogram46Snapback</code>), so errors accumulate.</p>'
                '<div class="grid chain">%s</div></section>' % (note("ideo:chain"), "".join(ch)))
    # inputs made for other pages
    ins = [card(first(v), k.split("/")[-1][3:].replace("_", " "), [t(v)], dst="ideo_" + k.split("/")[-1], max_side=900)
           for k, v in r.items() if k.startswith("ideo/int8_mp/in_")]
    ins += [card(first(r[k]), k.split("/")[-1].replace("_", " "), ["edit of a reference: “%s”" % E(sm.CLAY[:90] + "…"), t(r[k])],
                 dst="ideo_" + k.split("/")[-1], max_side=900) for k in ("ideo/clay_axe", "ideo/clay_helmet", "ideo/clay_helmet_s1", "ideo/clay_helmet_s2", "ideo/clay_helmet_s3") if k in r]
    secs.append('<section id="inputs"><h2>Made with Ideogram 4.6 for the other experiments</h2>%s<p class="sub">Test images for background '
                'removal, PAN2, Wan-Animate-2, Ming layers and the Direct3D-V3 clay references.</p><div class="grid auto">%s</div></section>'
                % (note("ideo:inputs"), "".join(ins)))
    body = ('<h1>Ideogram 4.6 (dev) in ComfyUI 0.48.0</h1><p class="lede">%s</p>%s%s%s'
            % (S.note("m048:ideo:lede"), table, note("ideo:verdict"), "".join(secs)))
    S.page("Ideogram 4.6", body, "ideogram46.html", css=S.CSS + CSS)
    return True


# ============================================================ BiRefNet-v2
BRN = [("v1", "BiRefNet v1", "the earlier general model"), ("v2_dis5k", "v2 · DIS5K", "dichotomous segmentation (fine detail)"),
       ("v2_lite", "v2 · lite DIS5K", "smaller backbone"), ("v2_hrsod", "v2 · HRSOD", "high-res salient objects"),
       ("v2_cod", "v2 · COD", "camouflaged objects")]


def birefnet():
    r = R("birefnet")
    if not r:
        return False
    ideo = R("ideogram")
    images = []
    for v in r.values():
        if v["image"] not in images:
            images.append(v["image"])
    rows, secs = [], []
    for m, name, sub in BRN:
        xs = [v for v in r.values() if v["model"] == m and v["resolution"] == 1024]
        if xs:
            rows.append('<tr><th>%s<br><span class="sub">%s</span></th><td class="n">%s</td><td class="n">%s</td></tr>'
                        % (name, sub, S.fmt_s(sorted(x["exec_s"] for x in xs)[len(xs) // 2]), S.gib(max(x["peak_vram_mib"] for x in xs))))
    for img in images:
        src = None
        k0 = next(k for k, v in r.items() if v["image"] == img)
        srcname = {"snowboarder": "snowboarder_airborne.png"}.get(img)
        if srcname:
            src = inp(srcname)
        elif "ideo/int8_mp/in_" + img in ideo:
            src = first(ideo["ideo/int8_mp/in_" + img])
        cols = [card(src, "input", [], dst="brn_in_" + img)] if src else []
        for m, name, _ in BRN:
            for res in (1024, 2048):
                v = r.get("brn/%s/%s_%d" % (img, m, res))
                if v:
                    cols.append(card(first(v, ext=".png") if not first(v, "_mask") else
                                     [p for p in map(host, v["outputs"]) if "_mask" not in p][0],
                                     "%s%s" % (name, " · 2048" if res == 2048 else ""), [t(v)], dst="brn_%s_%s_%d" % (img, m, res),
                                     alpha=True, max_side=1000))
        secs.append('<section id="%s"><h2>%s</h2>%s<div class="grid auto">%s</div></section>'
                    % (img, img.replace("_", " "), note("brn:" + img), "".join(cols)))
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>model (1024 px)</th><th>median time</th><th>peak VRAM (whole GPU)</th></tr></thead>'
             '<tbody>%s</tbody></table></div>' % "".join(rows))
    body = ('<h1>Background removal: BiRefNet v1 vs the four BiRefNet-v2 models</h1><p class="lede">%s</p>%s%s%s'
            % (S.note("m048:brn:lede"), table, note("brn:verdict"), "".join(secs)))
    S.page("BiRefNet-v2 background removal", body, "birefnet.html", css=S.CSS + CSS)
    return True


# ============================================================ Ming-Image
def ming():
    r, lm = R("ming"), {}
    p = os.path.join(M, "layer_metrics.json")
    if os.path.exists(p):
        lm = json.load(open(p))
    if not r and not lm:
        return False
    sm = mod("suites")
    secs = []
    scenes = []
    for v in r.values():
        if v["scene"] not in scenes:
            scenes.append(v["scene"])
    for n in scenes:
        cols = []
        for k, name in (("ming/t2i_0.1/" + n, "Ming 0.1 Design"), ("ming/t2i_0.2/" + n, "Ming 0.2 Design"), ("ming/ideogram/" + n, "Ideogram 4.6")):
            if k in r:
                cols.append(card(first(r[k]), name, [t(r[k])], dst=k.replace("/", "_"), alpha=n == "rgba_sticker", max_side=1600))
        secs.append('<section id="t2i_%s"><h2>%s <code>2048×2048</code></h2>%s<details><summary class="sub">prompt</summary><pre class="cap">%s</pre></details>'
                    '<div class="grid" style="--cols:%d">%s</div></section>'
                    % (n, n.replace("_", " "), note("ming:" + n), E(pretty(sm.ming_prompt(n))), len(cols), "".join(cols)))
    # layers
    cases = {}
    for k, v in lm.items():
        cases.setdefault(v["case"], {})[v["version"]] = v
    lsecs = []
    rows = []
    for case in ("xmas", "xmas3", "bbox", "kitchen", "bluenote", "espresso", "rigging"):
        if case not in cases:
            continue
        vers = dict(sorted(cases[case].items()))
        data = {"name": case, "specs": [], "versions": {}}
        anyv = next(iter(vers.values()))
        for line in anyv["spec"].splitlines():
            if line.startswith("Layer "):
                data["specs"].append(line.split(":", 1)[1].strip())
        for ver, v in vers.items():
            stem = "m048/layers/%s_%s" % (ver, case)
            data["versions"][ver] = {"frames": ["%s_%d.webp" % (stem, i) for i in range(v["n_layers"] + 1)],
                                     "input": stem + "_input.webp", "recomposite": stem + "_recomposite.webp",
                                     "w": v["width"], "h": v["height"], "coverage": [f["coverage"] for f in v["frames"][1:]],
                                     "psnr": {"re": v["psnr_recomposite"], "model": v["psnr_model_composite"]},
                                     "time": "%s, peak %s" % (S.fmt_s(v["exec_s"]), S.gib(v["peak_vram_mib"]))}
            rows.append('<tr><th><a href="#layers_%s">%s</a></th><td>%s</td><td class="n">%d</td><td class="n">%d×%d</td><td class="n">%s</td>'
                        '<td class="n">%s</td><td class="n">%.1f dB</td></tr>'
                        % (case, case, ver, v["n_layers"], v["width"], v["height"], S.fmt_s(v["exec_s"]), S.gib(v["peak_vram_mib"]),
                           v["psnr_recomposite"]))
        src = anyv.get("source") or ""
        lsecs.append('<section id="layers_%s"><h2>%s</h2>%s<details><summary class="sub">layer spec (the prompt)</summary><pre class="cap">%s</pre></details>'
                     '<div class="lv" data-case="%s"></div></section>'
                     % (case, LAYER_TITLES.get(case, case), note("layers:" + case), E(anyv["spec"]), E(json.dumps(data))))
    ltable = ('<div class="wrap"><table class="summary"><thead><tr><th>case</th><th>model</th><th>layers</th><th>size</th><th>time</th>'
              '<th>peak VRAM (whole GPU)</th><th>re-composite PSNR</th></tr></thead><tbody>%s</tbody></table></div>' % "".join(rows))
    shutil.copy2(os.path.join(S.HERE, "m048_layers.js"), os.path.join(S.SITE, "m048_layers.js"))
    body = ('<h1>Ming-Image: design generation and layer decomposition</h1><p class="lede">%s</p>%s'
            '<h2 id="layers">Design-Layer: one image in, editable RGBA layers out</h2><p class="lede">%s</p>%s%s%s'
            '<h2 id="t2i">Design: text to image</h2>%s%s'
            % (S.note("m048:ming:lede"), note("ming:verdict"), S.note("m048:layers:lede"), ltable, note("layers:verdict"), "".join(lsecs),
               note("ming:t2i_verdict"), "".join(secs)))
    S.page("Ming-Image", body, "ming.html", css=S.CSS + CSS, tail='<script src="m048_layers.js" defer></script>')
    return True


LAYER_TITLES = {
    "xmas": "Model-card sample: Christmas poster, 6 layers",
    "xmas3": "Same poster, asked for 3 coarse layers",
    "bbox": "Model-card sample: objects by bounding box",
    "kitchen": "Bounding boxes on a photograph (Ideogram's kitchen still)",
    "bluenote": "Ideogram's concert poster, my 5-layer spec",
    "espresso": "Ming's own infographic, decomposed by Ming",
    "rigging": "Model-card sample: character rigging, 11 parts (0.2 only)",
}


# ============================================================ PAN2
def pan2():
    r = R("pan2")
    if not r:
        return False
    cm = mod("captions")
    ideo = R("ideogram")
    rows, secs = [], []
    for variant, name, sub in (("fast", "FastPAN2", "8 steps · cfg 1 · VSA sparse attention 10%"),
                               ("full", "PAN2", "50 steps · cfg 2.5 · shift 9")):
        xs = [v for v in r.values() if v["variant"] == variant]
        if xs:
            rows.append('<tr><th>%s<br><span class="sub">%s</span></th><td class="n">%d</td><td class="n">%s</td><td class="n">%s</td></tr>'
                        % (name, sub, len(xs), S.fmt_s(sum(x["exec_s"] for x in xs) / len(xs)), S.gib(max(x["peak_vram_mib"] for x in xs))))
    for n, d in cm.CAPTIONS.items():
        cols = []
        if d.get("image"):
            src = first(ideo[d["image"]]) if d["image"] in ideo else inp(d["image"])
            cols.append(card(src, "start frame", ["Ideogram 4.6" if d["image"].startswith("ideo/") else "input"], dst="pan2_in_" + n, max_side=1248))
        for variant, name in (("fast", "FastPAN2"), ("full", "PAN2")):
            v = r.get("pan2/%s/%s" % (variant, n))
            cols.append(vcard(first(v, ext=".mp4") if v else None, name, [t(v)] if v else [], dst="pan2_%s_%s.mp4" % (variant, n)))
        secs.append('<section id="%s"><h2>%s <code>%s · 5 s · 24 fps</code></h2>%s<p><b>Request:</b> %s</p>'
                    '<details><summary class="sub">world-state caption I wrote for PAN2 (seven keys; the fixed negative is attached)</summary>'
                    '<pre class="cap">%s</pre></details><div class="grid" style="--cols:%d">%s</div></section>'
                    % (n, n.replace("_", " "), "image to video" if d.get("image") else "text to video", note("pan2:" + n), E(d["request"]),
                       E(json.dumps(d["caption"], indent=1, ensure_ascii=False)), len(cols), "".join(cols)))
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>model</th><th>clips</th><th>mean time</th><th>peak VRAM (whole GPU)</th></tr></thead>'
             '<tbody>%s</tbody></table></div>' % "".join(rows))
    body = ('<h1>PAN2 and FastPAN2 world-model video</h1><p class="lede">%s</p>%s%s%s'
            % (S.note("m048:pan2:lede"), table, note("pan2:verdict"), "".join(secs)))
    S.page("PAN2 / FastPAN2", body, "pan2.html", css=S.CSS + CSS)
    return True


# ============================================================ Wan-Animate-2
def wan():
    r = R("wan")
    if not r:
        return False
    ideo = R("ideogram")
    rows, secs, pairs = [], [], []
    for v in r.values():
        if v["pair"] not in pairs:
            pairs.append(v["pair"])
    sm = mod("suites")
    for variant, name, sub in (("lora", "Wan-Animate-2 + lightx2v LoRA", "6 steps lcm · the template"),
                               ("distill", "Wan-Animate-2 distilled", "10 steps lcm · no LoRA")):
        xs = [v for v in r.values() if v["variant"] == variant]
        if xs:
            rows.append('<tr><th>%s<br><span class="sub">%s</span></th><td class="n">%d</td><td class="n">%s</td><td class="n">%s</td></tr>'
                        % (name, sub, len(xs), S.fmt_s(sum(x["exec_s"] for x in xs) / len(xs)), S.gib(max(x["peak_vram_mib"] for x in xs))))
    for n in pairs:
        ref, drv, character, motion = sm.WAN_PAIRS[n]
        src = first(ideo[ref]) if ref in ideo else inp(ref)
        ins = [card(src, "reference character", [], dst="wan_ref_" + n, max_side=800),
               vcard(inp(drv), "driving video", [], dst="wan_drv_" + drv)]
        cols = []
        for variant, name in (("lora", "LoRA · 6 steps"), ("distill", "distilled · 10 steps")):
            v = r.get("wan/%s/%s" % (variant, n))
            cols.append(vcard(first(v, "_sbs") if v else None, name + " · driver | result", [t(v)] if v else [], dst="wan_%s_%s.mp4" % (variant, n)))
        secs.append('<section id="%s"><h2>%s</h2>%s<p class="sub"><b>Character:</b> %s<br><b>Motion:</b> %s</p>'
                    '<div class="grid inputs" style="--cols:4">%s</div><div class="grid" style="--cols:2;margin-top:12px">%s</div></section>'
                    % (n, n.replace("_", " "), note("wan:" + n), E(character), E(motion), "".join(ins), "".join(cols)))
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>model</th><th>clips</th><th>mean time</th><th>peak VRAM (whole GPU)</th></tr></thead>'
             '<tbody>%s</tbody></table></div>' % "".join(rows))
    body = ('<h1>Wan-Animate-2: animate a still from a driving video</h1><p class="lede">%s</p>%s%s%s'
            % (S.note("m048:wan:lede"), table, note("wan:verdict"), "".join(secs)))
    S.page("Wan-Animate-2", body, "wananimate2.html", css=S.CSS + CSS)
    return True


# ============================================================ Direct3D-V3 (a section of 3d.html)
def direct3d_section():
    r = R("direct3d")
    if not r:
        return ""
    ideo = R("ideogram")
    secs, rows = [], []
    objs = []
    for v in r.values():
        if v["obj"] not in objs:
            objs.append(v["obj"])

    def viewer(path, cap):
        rel = S.link(path, "m048/3d/" + os.path.basename(path))
        mb = os.path.getsize(path) / 1e6
        return ('<div class="clip"><h3>%s</h3><model-viewer src="%s" camera-controls touch-action="pan-y" shadow-intensity="0.6" '
                'exposure="1.1" environment-image="neutral" reveal="manual"><button slot="poster" class="load" '
                'onclick="this.closest(\'model-viewer\').dismissPoster()">Load %.0f MB model</button></model-viewer>'
                '<p class="files"><a href="%s" download>GLB · %.0f MB</a></p></div>' % (E(cap), rel, mb, rel, mb))
    for o in objs:
        for cond in ("clay", "rgb"):
            v = r.get("d3d/%s/%s" % (o, cond))
            if not v:
                continue
            rows.append('<tr><th><a href="#d3d_%s">%s · %s reference</a></th><td class="n">%s</td><td class="n">%s</td></tr>'
                        % (o, o, cond, S.fmt_s(v["exec_s"]), S.gib(v["peak_vram_mib"])))
        ins = []
        rgb = {"axe": None, "helmet": "ideo/int8_mp/in_helmet"}[o]
        rgb_src = first(ideo[rgb]) if rgb and rgb in ideo else inp("viking_wolf_rune_axe.png")
        ins.append(card(rgb_src, "image (Pixal3D input)", [], dst="d3d_rgb_" + o, max_side=800))
        clay = {"axe": "ideo/clay_axe", "helmet": "ideo/clay_helmet_s2"}[o]  # the seed-42 helmet edit failed
        if clay in ideo:
            ins.append(card(first(ideo[clay]), "clay reference (Ideogram edit)", [], dst="d3d_clay_" + o, max_side=800))
        mv = []
        any_v = r.get("d3d/%s/clay" % o) or r.get("d3d/%s/rgb" % o)
        coarse = first(any_v, "_coarse_0") if any_v else None
        if coarse:
            mv.append(viewer(coarse, "Pixal3D coarse mesh (input), 600 k faces"))
        for cond in ("clay", "rgb"):
            v = r.get("d3d/%s/%s" % (o, cond))
            if v:
                p = first(v, "_d3d1536") or first(v, "_final2m")
                if p:
                    mv.append(viewer(p, "Direct3D-V3 1536 · %s reference, 600 k faces" % cond))
        stages = r.get("d3d/%s/clay" % o)
        st = [viewer(first(stages, "_d3d%d" % s), "clay reference · stage %d" % s) for s in (512, 1024) if stages and first(stages, "_d3d%d" % s)]
        secs.append('<section id="d3d_%s"><span class="kind sub">mesh refinement</span><h2>Direct3D-V3: %s</h2>%s'
                    '<div class="grid inputs" style="--cols:6">%s</div><div class="grid no-lightbox" style="--cols:3;margin-top:12px">%s</div>'
                    '<details style="margin-top:10px"><summary class="sub">the cascade\'s earlier stages (clay reference)</summary>'
                    '<div class="grid no-lightbox" style="--cols:2;margin-top:8px">%s</div></details></section>'
                    % (o, o, note("d3d:" + o), "".join(ins), "".join(mv), "".join(st)))
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>Direct3D-V3 run</th><th>time (Pixal3D + 3 stages)</th><th>peak VRAM (whole GPU)</th></tr></thead>'
             '<tbody>%s</tbody></table></div>' % "".join(rows))
    return '<h2 id="direct3d">Direct3D-V3 refinement (ComfyUI 0.48.0)</h2><p class="lede">%s</p>%s%s%s' % (
        S.note("m048:d3d:lede"), table, note("d3d:verdict"), "".join(secs))


# ============================================================ entry
PAGES = [("ideogram46.html", "Ideogram 4.6", ideogram46), ("birefnet.html", "BiRefNet-v2 background removal", birefnet),
         ("ming.html", "Ming-Image design + layers", ming), ("pan2.html", "PAN2 / FastPAN2", pan2),
         ("wananimate2.html", "Wan-Animate-2", wan)]


def build(site_module):
    global S, M
    S = site_module
    M = os.path.join(S.NM, "m048")
    made = []
    for path, _, fn in PAGES:
        if fn():
            made.append(path)
    return made
