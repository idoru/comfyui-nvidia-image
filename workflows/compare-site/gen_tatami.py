"""tatami.html: Comfy Tatami, texture image -> PBR maps (ComfyUI 0.49.2).

Called from gen_site.py, whose helpers it uses (S = the gen_site module). Results come from
<output>/newmodels/m048/tatami.json, written by `workflows/run.py tatami` (workflows/tatami/suites.py).
The interactive viewer is tatami.js; it reads the material list this module embeds as JSON.
"""
import html
import json
import os
import re
import statistics

E = html.escape
S = None
MAPS = ("basecolor", "normal", "height", "roughness", "ao")
MAP_TITLE = {"basecolor": "Basecolor", "normal": "Normal", "height": "Height", "roughness": "Roughness", "ao": "Ambient occlusion"}
GROUPS = [("photo", "Photographs and the template's own input"), ("built", "Built surfaces"), ("organic", "Fabric and leather"),
          ("natural", "Natural ground"), ("stylised", "Stylised: sci-fi, fantasy, anime, surreal"),
          ("hard", "Hard cases: baked lighting, and a picture that is not a texture"), ("template", "The text-to-material template")]
LABEL = {"sandstone": "Stratified sandstone (template input)", "brick_photo": "Brick wall (real photo)", "fur": "Snow-leopard fur",
         "cobblestone": "Wet cobblestone", "oak_planks": "Oak planks", "rusty_plate": "Rusty riveted plate", "terrazzo": "Terrazzo",
         "tatami": "Tatami mat", "knit_wool": "Cable-knit wool", "leather": "Tooled leather", "forest_moss": "Mossy forest floor",
         "cracked_mud": "Cracked mud", "lava_crust": "Lava crust", "cracked_ice": "Cracked ice", "scifi_panels": "Sci-fi hull panels",
         "dragon_scales": "Dragon scales", "handpainted_stone": "Hand-painted stylised stone", "clockwork": "Surreal clockwork floor",
         "raking_light_slate": "Slate under raking sunlight", "street_perspective": "Street photo (not a texture)",
         "forest": "Tropical forest floor (template prompt)"}

CSS = """
#tat-viewer { padding:0; overflow:hidden }
.tv-main { display:grid; grid-template-columns:minmax(0,1fr) 320px; min-height:560px }
@media (max-width:980px) { .tv-main { grid-template-columns:1fr } }
.tv-stage { position:relative; background:radial-gradient(ellipse at 50% 40%, #3a3d44 0%, #15161a 75%); min-height:560px }
.tv-stage canvas { position:absolute; inset:0; width:100%; height:100%; display:block; cursor:grab; touch-action:none }
.tv-stage canvas:active { cursor:grabbing }
.tv-msg { position:absolute; left:12px; bottom:10px; color:#ddd; font-size:13px; text-shadow:0 1px 2px #000 }
.tv-help { position:absolute; right:12px; bottom:10px; color:#bbb; font-size:12px; text-shadow:0 1px 2px #000 }
.tv-side { padding:14px 16px; border-left:1px solid var(--line); display:flex; flex-direction:column; gap:12px }
.tv-title { font-size:17px; font-weight:600; margin:0 } .tv-sub { color:var(--mute); font-size:13px; margin:0 }
.tv-row { display:flex; flex-direction:column; gap:4px } .tv-row > span { font-size:12px; color:var(--mute) }
.tv-seg { display:flex; flex-wrap:wrap; border:1px solid var(--line); border-radius:6px; overflow:hidden; width:max-content; max-width:100% }
.tv-seg button { font:inherit; font-size:13px; padding:4px 9px; border:0; background:var(--card); color:var(--ink); cursor:pointer }
.tv-seg button + button { border-left:1px solid var(--line) }
.tv-seg button[aria-pressed=true] { background:var(--accent); color:#fff }
.tv-checks { display:flex; flex-wrap:wrap; gap:4px 14px; font-size:13px }
.tv-side input[type=range] { width:100% }
.tv-mats { display:grid; grid-template-columns:repeat(auto-fill,minmax(92px,1fr)); gap:8px; padding:12px 16px; border-top:1px solid var(--line) }
.tv-mats button { all:unset; cursor:pointer; display:flex; flex-direction:column; gap:3px; font-size:11.5px; line-height:1.2; color:var(--ink) }
.tv-mats img { width:100%; aspect-ratio:1; object-fit:cover; border-radius:5px; outline:2px solid transparent; outline-offset:1px }
.tv-mats button[aria-pressed=true] img { outline-color:var(--accent) }
.tv-mats button:focus-visible img { outline-color:var(--accent) }
.mat-grid { display:grid; grid-template-columns:repeat(7,minmax(0,1fr)); gap:8px }
@media (max-width:1100px) { .mat-grid { grid-template-columns:repeat(4,minmax(0,1fr)) } }
@media (max-width:600px) { .mat-grid { grid-template-columns:repeat(2,minmax(0,1fr)) } }
.mat-grid figure { margin:0 } .mat-grid figcaption { font-size:12px; color:var(--mute); margin-top:3px }
.mat-grid img { width:100%; aspect-ratio:1; object-fit:cover; border-radius:5px; display:block; background:#000 }
.mat-head { display:flex; flex-wrap:wrap; align-items:baseline; gap:6px 14px; margin:0 0 8px }
.mat-head h3 { font-size:16px; margin:0 } .mat-head .sub { margin:0 }
.mat + .mat { border-top:1px solid var(--line); margin-top:14px; padding-top:14px }
details.prompt summary { cursor:pointer; color:var(--mute); font-size:12px } details.prompt p { font-size:13px; margin:4px 0 0 }
.cmp { display:grid; grid-template-columns:repeat(var(--cols,3),minmax(0,1fr)); gap:10px }
@media (max-width:900px) { .cmp { grid-template-columns:1fr 1fr } }
.cmp figure { margin:0 } .cmp img { width:100%; border-radius:5px; display:block; background:#000 }
.cmp figcaption { font-size:13px; margin-top:4px } .cmp figcaption .sub { display:block }
"""


def R():
    p = os.path.join(S.NM, "m048", "tatami.json")
    return {k: v for k, v in json.load(open(p)).items() if v.get("status") == "success"} if os.path.exists(p) else {}


def host(p):
    i = p.find("/output")
    return os.path.join(S.REPO, p[i + 1:]) if i >= 0 else p


def out(v, tag):
    """The output whose name ends _<tag>_NNNNN.png (SaveImageAdvanced: a map) or _<tag>_NNNNN_.png (SaveImage: "texture")."""
    xs = sorted(host(p) for p in v["outputs"] if re.search(r"_%s_\d{5}_?\.\w+$" % re.escape(tag), os.path.basename(p)))
    return xs[0] if xs else None


def tex_src(r, key):
    """The input image of a material job: its generated texture, or the fetched photo."""
    v = r[key]
    if key.startswith("t2mat/"):
        return out(v, "texture")
    src = v.get("source", "")
    if src.startswith("tex/"):
        t = r.get(src)
        return host(sorted(t["outputs"])[0]) if t else None
    return os.path.join(S.REPO, "workflows", "tatami", "assets", "fetched", src)


def img(src, rel, side=640, q=3):
    return S.web_jpg(src, "tatami/img/" + rel + ".jpg", side, q)


def square(src, rel, side=1024):
    """Viewer texture: centre square crop, side x side (power of two for WebGL 1 REPEAT + mipmaps), webp."""
    dst = os.path.join(S.SITE, "tatami/gl", rel + ".webp")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
        S.ffmpeg("-i", src, "-vf", "crop='min(iw,ih)':'min(iw,ih)',scale=%d:%d:flags=lanczos,format=rgb24" % (side, side),
                 "-c:v", "libwebp", "-quality", "92", dst)
    return "tatami/gl/" + rel + ".webp"


def offset(src, rel, side=640):
    """The image wrapped by half its size both ways (what the template's Offset Image node shows):
    a seam, if there is one, runs through the middle as a cross."""
    dst = os.path.join(S.SITE, "tatami/img", rel + ".jpg")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
        S.ffmpeg("-i", src, "-filter_complex",
                 "[0]format=rgb24,split[a][b];[a][b]hstack[r];[r]split[c][d];[c][d]vstack,crop=iw/2:ih/2:iw/4:ih/4,"
                 "scale='if(gt(iw,ih),min(%d,iw),-2)':'if(gt(iw,ih),-2,min(%d,ih))':flags=lanczos" % (side, side),
                 "-q:v", "3", dst)
    return "tatami/img/" + rel + ".jpg"


def crop(src, rel, frac=0.25, side=560):
    """The centre `frac` of the image (by side), scaled to `side`: equal content at every input size."""
    dst = os.path.join(S.SITE, "tatami/img", rel + ".jpg")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
        S.ffmpeg("-i", src, "-vf", "format=rgb24,crop=iw*%g:ih*%g,scale=%d:-2:flags=lanczos" % (frac, frac, side), "-q:v", "2", dst)
    return "tatami/img/" + rel + ".jpg"


def full(src, rel):
    return S.link(src, "tatami/png/" + rel + os.path.splitext(src)[1])


def fig(src, rel, cap, sub="", kind="img"):
    if not src:
        return '<figure><p class="sub">%s: not run</p></figure>' % E(cap)
    th = offset(src, rel) if kind == "offset" else img(src, rel)
    return ('<figure><a href="%s"><img src="%s" loading="lazy" alt="%s"></a><figcaption>%s%s</figcaption></figure>'
            % (full(src, rel), th, E(cap), E(cap), '<span class="sub">%s</span>' % sub if sub else ""))


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def tatami():
    r = R()
    mats = [k for k in r if k.startswith(("mat/", "t2mat/"))]
    if not mats:
        return False
    order = {g: i for i, (g, _) in enumerate(GROUPS)}
    mats.sort(key=lambda k: (order.get(r[k].get("group"), 99), list(r).index(k)))

    # ---- viewer data
    vmats = []
    for k in mats:
        v, name = r[k], k.split("/", 1)[1]
        src = tex_src(r, k)
        maps = {m: square(out(v, m), "%s_%s" % (name, m)) for m in MAPS if out(v, m)}
        if src:
            maps["input"] = square(src, name + "_input")
        tiles = v.get("seamless", True)
        vmats.append({"id": name, "label": LABEL.get(name, name), "tiles": tiles,
                      "thumb": img(src or out(v, "basecolor"), name + "_thumb", 200, 4),
                      "sub": "%s · 5 maps in %s%s" % (dict(GROUPS).get(v.get("group"), ""), S.fmt_s(v["exec_s"]),
                                                       "" if tiles else " · does not tile"),
                      "maps": maps})
    # Normal-map green channel: +1 keeps the decoded y (OpenGL, +Y up); -1 flips it (DirectX). See tatami.md.
    data = {"materials": vmats, "flipY": float(S.note("tat:flipY") or 1)}
    viewer = ('<section id="tat-viewer"><div class="tv-main"><div class="tv-stage"><canvas aria-label="material preview"></canvas>'
              '<div class="tv-msg"></div><div class="tv-help">drag: orbit · shift-drag: light · wheel: zoom</div></div>'
              '<div class="tv-side"><div><p class="tv-title"></p><p class="tv-sub"></p></div>'
              '<div class="tv-row"><span>Shape</span><div class="tv-seg" data-ctl="shape"></div></div>'
              '<div class="tv-row"><span>Show</span><div class="tv-seg" data-ctl="show"></div></div>'
              '<div class="tv-row"><span>Tiling</span><div class="tv-seg" data-ctl="tile"></div></div>'
              '<div class="tv-row"><span>Maps used when lit</span><div class="tv-checks" data-ctl="maps"></div></div>'
              '<div class="tv-row"><span>Parallax depth</span><input type="range" min="0" max="3" step="0.05" data-ctl="hscale"></div>'
              '<div class="tv-row"><span>Light elevation</span><input type="range" min="0.05" max="1.5" step="0.01" data-ctl="light"></div>'
              '<div class="tv-row"><span>Exposure</span><input type="range" min="0.3" max="3" step="0.05" data-ctl="exposure"></div>'
              '<p class="sub">%s</p></div></div><div class="tv-mats"></div></section>' % S.note("tat:viewer_help"))

    # ---- timing table
    tex = [v for k, v in r.items() if k.startswith("tex/") and v.get("seamless", True)]
    gen = [r[k] for k in mats if k.startswith("mat/") and r[k].get("source", "").startswith("tex/") and r[k].get("seamless", True)]
    rows = []

    def row(label, sub, vs):
        vs = [x for x in vs if x]
        if vs:
            rows.append('<tr><th>%s<br><span class="sub">%s</span></th><td class="n">%s</td><td class="n">%s</td><td class="n">%d</td></tr>'
                        % (label, sub, S.fmt_s(med(x["exec_s"] for x in vs)), S.gib(max(x["peak_vram_mib"] for x in vs)), len(vs)))
    row("Text → seamless texture", "MiniMax-H3-Image int8, 2048², 6 steps", tex)
    row("Texture → 5 PBR maps", "Qwen-Image-Edit-2509 int8 + 5 LoRAs, 2048² input, 1 step each", gen)
    row("Text → texture → 5 maps, one graph", "the image_tatami_t2mat template as shipped", [r.get("t2mat/forest")])
    for m in MAPS:
        row("&nbsp;&nbsp;only %s" % MAP_TITLE[m].lower(), "one LoRA, 2048² sandstone", [r.get("abl/map_" + m)])
    for side in (1024, 4096):
        row("Texture → 5 maps at %d²" % side, "the input resized first", [v for k, v in r.items() if k.startswith("abl/") and k.endswith("_%d" % side)])
    table = ('<div class="wrap"><table class="summary"><thead><tr><th>step</th><th>median time</th><th>peak VRAM (whole GPU)</th><th>runs</th></tr></thead>'
             '<tbody>%s</tbody></table></div>' % "".join(rows))

    # ---- materials, by group
    secs = []
    for g, title in GROUPS:
        ks = [k for k in mats if r[k].get("group") == g]
        if not ks:
            continue
        blocks = []
        for k in ks:
            v, name = r[k], k.split("/", 1)[1]
            src = tex_src(r, k)
            tiles = v.get("seamless", True)
            tv = r.get(v.get("source", "")) if v.get("source", "").startswith("tex/") else None
            figs = [fig(src, name + "_input", "texture (MiniMax-H3-Image)" if tv or k.startswith("t2mat") else "input photo")]
            figs += [fig(out(v, m), "%s_%s" % (name, m), MAP_TITLE[m]) for m in MAPS]
            figs.append(fig(out(v, "normal"), name + "_normal_offset", "normal, offset ½" if tiles else "normal, offset ½ (not tiled)",
                            kind="offset"))
            times = "maps %s" % S.fmt_s(v["exec_s"])
            if tv:
                times = "texture %s · %s" % (S.fmt_s(tv["exec_s"]), times)
            prompt = (tv or v).get("prompt")
            blocks.append('<div class="mat" id="%s"><div class="mat-head"><h3>%s</h3><p class="sub">%s · peak %s · <a href="#view=%s">view lit &uarr;</a></p></div>'
                          '%s<div class="mat-grid">%s</div>%s</div>'
                          % (name, E(LABEL.get(name, name)), times, S.gib(v["peak_vram_mib"]), name,
                             '<div class="verdict">%s</div>' % S.note("tat:" + name) if S.note("tat:" + name) else "",
                             "".join(figs),
                             '<details class="prompt"><summary>prompt</summary><p>%s</p></details>' % E(prompt) if prompt else ""))
        secs.append('<section id="g-%s"><h2>%s</h2>%s%s</section>' % (g, E(title), S.note("tat:g:" + g), "".join(blocks)))

    # ---- ablations
    abl = []
    a_off, base = r.get("abl/sandstone_noseam"), r.get("mat/sandstone")
    if a_off and base:
        abl.append('<section id="abl-seam"><h2>Seamless tiling on vs off (sandstone, which tiles)</h2>%s<div class="cmp" style="--cols:4">%s</div></section>'
                   % (S.note("tat:abl:seam"), "".join([
                       fig(out(base, "normal"), "sandstone_normal_offset", "normal · tiling on", "offset ½", "offset"),
                       fig(out(a_off, "normal"), "abl_noseam_normal_offset", "normal · tiling off", "offset ½", "offset"),
                       fig(out(base, "height"), "sandstone_height_offset", "height · tiling on", "offset ½", "offset"),
                       fig(out(a_off, "height"), "abl_noseam_height_offset", "height · tiling off", "offset ½", "offset")])))
    a_on, bp = r.get("abl/brick_photo_seam"), r.get("mat/brick_photo")
    if a_on and bp:
        abl.append('<section id="abl-photo"><h2>A photo that does not tile: tiling off (as the template advises) vs on</h2>%s<div class="cmp" style="--cols:4">%s</div></section>'
                   % (S.note("tat:abl:photo"), "".join([
                       fig(out(bp, "normal"), "brick_photo_normal", "normal · tiling off"),
                       fig(out(a_on, "normal"), "abl_brick_seam_normal", "normal · tiling on"),
                       fig(out(bp, "basecolor"), "brick_photo_basecolor", "basecolor · tiling off"),
                       fig(out(a_on, "basecolor"), "abl_brick_seam_basecolor", "basecolor · tiling on")])))
    res_rows = []
    for name in ("sandstone", "cobblestone", "scifi_panels"):
        cells = []
        for side, key in ((1024, "abl/%s_1024" % name), (2048, "mat/" + name), (4096, "abl/%s_4096" % name)):
            v = r.get(key)
            for m in ("normal", "height"):
                if v and out(v, m):
                    cells.append('<figure><a href="%s"><img src="%s" loading="lazy" alt=""></a><figcaption>%s · %d² <span class="sub">%s · centre ¼</span></figcaption></figure>'
                                 % (full(out(v, m), "%s_%s_%d" % (name, m, side)), crop(out(v, m), "res_%s_%s_%d" % (name, m, side)),
                                    MAP_TITLE[m], side, S.fmt_s(v["exec_s"])))
        if cells:
            res_rows.append('<h3>%s</h3><div class="cmp" style="--cols:6">%s</div>' % (E(LABEL.get(name, name)), "".join(cells)))
    if res_rows:
        abl.append('<section id="abl-res"><h2>Input size: 1024² vs 2048² (the template) vs 4096²</h2>%s%s</section>'
                   % (S.note("tat:abl:res"), "".join(res_rows)))

    nav_groups = " · ".join('<a href="#g-%s">%s</a>' % (g, E(t.split(":")[0])) for g, t in GROUPS if any(r[k].get("group") == g for k in mats))
    body = ('<h1>Comfy Tatami: texture → PBR material maps</h1><p class="lede">%s</p>%s'
            '<script type="application/json" id="tat-data">%s</script>%s%s<p>%s · <a href="#abl-seam">ablations</a></p>%s%s<section><h2>How it works</h2>%s</section>'
            % (S.note("tat:lede"), viewer, json.dumps(data).replace("</", "<\\/"), table, '<div class="verdict">%s</div>' % S.note("tat:verdict"),
               nav_groups, "".join(secs), "".join(abl), S.note("tat:how")))
    S.page("Comfy Tatami PBR materials", body, "tatami.html", css=S.CSS + CSS, tail='<script src="tatami.js"></script>')
    import shutil
    shutil.copy2(os.path.join(S.HERE, "tatami.js"), os.path.join(S.SITE, "tatami.js"))
    return True


def build(site_module):
    global S
    S = site_module
    return ["tatami.html"] if tatami() else []
