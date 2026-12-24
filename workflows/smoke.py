#!/usr/bin/env python3
"""Smoke test: run every workflow in this directory once, as a check of a setup.

    python3 workflows/smoke.py --validate          # build + check every graph, run nothing
    python3 workflows/smoke.py                     # run them all (about an hour on an RTX PRO 6000)
    python3 workflows/smoke.py --only 'ltx|h3'     # a subset (regex on job keys)
    python3 workflows/smoke.py --list
    LANE=1 python3 workflows/smoke.py              # against the second lane

--validate is the first thing to run on a new box: it builds every graph and checks
it against the live server's /object_info (node classes, links, input types, and
every COMBO value -- which is what proves a model file is present, and in the right
category directory), without queueing anything. It uploads the inputs it needs.

Some workflows consume another one's output (RelayVSR upscales a HyperFlow clip,
BiRefNet cuts out an Ideogram still, ...). By default those inputs come from the
checked-in copies under <family>/assets/, so each job stands alone and one failure
does not cascade. --regen uses the producing job's fresh output instead, testing
the chain end to end; --regen --update-assets then copies those outputs over the
checked-in copies (for maintainers; generation is not bit-exact, so this is a
deliberate refresh, not a no-op).

Results: <output>/newmodels/smoke/results.json. Outputs: smoke/ in the lane's
output directory. Every run reruns everything unless --resume is given.
"""
import argparse
import json
import os
import shutil
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from comfy_client import Comfy  # noqa: E402
from fetch_assets import fetch  # noqa: E402
from jobs import Job, Ctx, load, run_jobs  # noqa: E402
from lanes import RESULTS  # noqa: E402
import validate as V  # noqa: E402


def A(family, name):
    """Path of a checked-in input."""
    return os.path.join(HERE, family, "assets", name)


def F(family, name):
    """Path of a fetched third-party input (lib/fetch_assets.py)."""
    return os.path.join(HERE, family, "assets", "fetched", name)


def P(key):
    return "smoke/" + key.replace("/", "_")


def frozen(family, name, key, inputs=()):
    """A checked-in API JSON as is, with its inputs uploaded and its outputs under smoke/."""
    def build(c):
        g = json.load(open(os.path.join(HERE, family, name)))
        for nid, field, path in inputs:
            g[nid]["inputs"][field] = c.dep(path[1:]) if path.startswith("@") else c.up(path)
        for n in g.values():
            if "filename_prefix" in n["inputs"]:
                tail = n["inputs"]["filename_prefix"].rsplit("/", 1)[-1]
                n["inputs"]["filename_prefix"] = P(key) + "/" + tail
        return g
    return build


def jobs():
    ltx = load("ltx-2.5")
    h3 = load("minimax-h3")
    hfb = load("hyperflow-h3-flash", "bench")
    pih3 = load("pi-h3")
    regen = load("regen-2k")
    ups = load("image-upscale")
    lc = load("longcat-avatar")
    yue = load("yue2")
    b3d = load("3d")
    ideo = load("ideogram-4.6")
    ideo_s = load("ideogram-4.6", "suites")
    brn = load("birefnet-v2")
    ming = load("ming-image")
    ming_s = load("ming-image", "suites")
    pan2 = load("pan2")
    cap = load("pan2", "captions")
    wan = load("wan-animate-2")
    wan_s = load("wan-animate-2", "suites")
    tat = load("tatami")

    sary = A("minimax-h3", "h3_i2v_sarychev_704x576.png")
    shave_prompt = open(A("ltx-2.5", "make_shave_source.sh")).read().split('PROMPT="', 1)[1].split('"', 1)[0]
    shave_prompt = " ".join(shave_prompt.replace("\\\n", " ").split())
    fox = hfb.PROMPTS["fox"]
    J = []

    def job(key, build, **kw):
        J.append(Job(key, build, **kw))

    # -- LTX-2.5: the four t2v/i2v snapshots' fast pair, and the six IC-LoRAs ------------------
    job("ltx-2.5/t2v", frozen("ltx-2.5", "ltx25_t2v_single_stage.json", "ltx-2.5/t2v"))
    job("ltx-2.5/i2v", frozen("ltx-2.5", "ltx25_i2v_single_stage.json", "ltx-2.5/i2v", [("30", "image", sary)]))
    # producer of assets/iclora_shave_960x544.mp4 (assets/make_shave_source.sh)
    job("ltx-2.5/shave_source", lambda c: ltx.build(shave_prompt, 20260812, filename_prefix=P("ltx-2.5/shave_source")))
    job("ltx-2.5/v2v_shave", frozen("ltx-2.5", "ltx25_iclora_v2v_shave.json", "ltx-2.5/v2v_shave",
                                    [("3", "file", "@ltx-2.5/shave_source")]),
        deps=["ltx-2.5/shave_source"], assets={"ltx-2.5/shave_source": A("ltx-2.5", "iclora_shave_960x544.mp4")})
    for name, ins in (("union_control", [("3", "file", "iclora_union_768x576.mp4")]),
                      ("outpaint", [("4", "file", "iclora_outpaint_576x768.mp4")]),
                      ("motion_track", [("7", "image", "iclora_track_1024x576.png")]),
                      ("inpaint", [("3", "file", "iclora_inpaint_1024x576.mp4"),
                                   ("4", "file", "iclora_inpaint_mask_1024x576.mp4")]),
                      ("ingredients", [("3", "image", "iclora_sheet_960x544.png")])):
        job("ltx-2.5/" + name, frozen("ltx-2.5", "ltx25_iclora_%s.json" % name, "ltx-2.5/" + name,
                                      [(n, f, A("ltx-2.5", p)) for n, f, p in ins]))

    # -- MiniMax-H3 and the few-step H3 variants ------------------------------------------------
    job("minimax-h3/t2v", frozen("minimax-h3", "minimax_h3_t2v.json", "minimax-h3/t2v"))
    job("minimax-h3/i2v", frozen("minimax-h3", "minimax_h3_i2v.json", "minimax-h3/i2v", [("200", "image", sary)]))
    job("minimax-h3/r2v", frozen("minimax-h3", "minimax_h3_r2v.json", "minimax-h3/r2v",
                                 [("210", "image", A("minimax-h3", "h3_r2v_sunflowers_576x736.png")),
                                  ("211", "image", A("minimax-h3", "h3_r2v_ninthwave_800x512.png"))]))
    # producer of relayvsr/assets/h3flash_cafe_864x480.mp4: the HyperFlow bench's flash6/cafe clip
    cafe = next(s for s in hfb.SCENES if s[0] == "cafe")
    job("hyperflow-h3-flash/t2v_cafe", lambda c: hfb.make("flash6", cafe, P("hyperflow-h3-flash/t2v_cafe")))
    job("pi-h3/t2v_4step", lambda c: pih3.build(fox, hfb.SEED, 864, 480, steps=4,
                                                filename_prefix=P("pi-h3/t2v_4step")))
    job("regen-2k/draft", lambda c: regen.build_draft(fox, hfb.SEED, "smoke_fox", source="pi4",
                                                      filename_prefix=P("regen-2k/draft")))
    job("regen-2k/refine", lambda c: regen.build_refine(fox, hfb.SEED, "smoke_fox", filename_prefix=P("regen-2k/refine")),
        deps=["regen-2k/draft"])  # reads the draft's latent cache inside the container: same lane, no copy
    job("relayvsr/x4", frozen("relayvsr", "relayvsr_x4.json", "relayvsr/x4", [("1", "file", "@hyperflow-h3-flash/t2v_cafe")]),
        deps=["hyperflow-h3-flash/t2v_cafe"],
        assets={"hyperflow-h3-flash/t2v_cafe": A("relayvsr", "h3flash_cafe_864x480.mp4")})

    # -- images -------------------------------------------------------------------------------------
    job("p-h3-image/t2i", frozen("p-h3-image", "p_h3_image_t2i.json", "p-h3-image/t2i"))
    job("minimax-h3-image/t2i", frozen("minimax-h3-image", "minimax_h3_image_t2i.json", "minimax-h3-image/t2i"))
    job("image-upscale/seedvr2_3b_x2", lambda c: ups.build("seedvr2_3b", c.up(sary), factor=2,
                                                           prefix=P("image-upscale/seedvr2_3b_x2")))
    helmet = ideo_s.IDEO_T2I["in_helmet"]
    # producers of birefnet-v2/assets/ideogram_helmet_1024.png and 3d/assets/ideogram_clay_axe_1024.png
    job("ideogram-4.6/helmet", lambda c: ideo.ideogram(helmet["prompt"], helmet["w"], helmet["h"],
                                                       prefix=P("ideogram-4.6/helmet")))
    job("ideogram-4.6/clay_axe", lambda c: ideo.ideogram(ideo_s.CLAY, 1024, 1024, refs=[c.up(F("3d", "viking_wolf_rune_axe.png"))],
                                                         prefix=P("ideogram-4.6/clay_axe")))
    job("birefnet-v2/helmet", lambda c: brn.birefnet(c.dep("ideogram-4.6/helmet", r"helmet_\d+_\.png$"), "v2_dis5k",
                                                     prefix=P("birefnet-v2/helmet")),
        deps=["ideogram-4.6/helmet"], assets={"ideogram-4.6/helmet": A("birefnet-v2", "ideogram_helmet_1024.png")})
    job("ming-image/t2i", lambda c: ming.ming_t2i(ming_s.MING_T2I["flow_landing"], "0.2", 2048, 2048,
                                                  prefix=P("ming-image/t2i")))
    job("ming-image/layers_xmas", lambda c: ming.ming_layers(
        c.up(F("ming-image", "ming_christmas_poster_input.png")),
        open(F("ming-image", "ming_christmas_poster_prompt.txt")).read().strip(), 6, 896, 1088, "0.2",
        prefix=P("ming-image/layers_xmas")))

    # -- video from images, avatars, music ------------------------------------------------------------
    plaza = cap.CAPTIONS["plaza_walk"]
    job("pan2/fast_plaza", lambda c: pan2.pan2(cap.ser(plaza["caption"]), cap.negative(5.0), image=c.up(A("pan2", plaza["image"])),
                                               seconds=5.0, variant="fast", prefix=P("pan2/fast_plaza")))
    ref, drv, character, motion = wan_s.WAN_PAIRS["mech_girl"]
    job("wan-animate-2/mech_girl", lambda c: wan.wan_animate2(c.up(F("wan-animate-2", ref)), c.up(F("wan-animate-2", drv)),
                                                              character, motion, "lora", prefix=P("wan-animate-2/mech_girl")))
    job("longcat-avatar/1seg", lambda c: lc.build(
        c.up(A("longcat-avatar", "portrait_old_man_576x768.png")), c.up(A("longcat-avatar", "jfk_3.72s.wav")),
        "An old man speaks to the camera with a calm, serious expression.", 576, 768, 1, seed=1,
        prefix=P("longcat-avatar/1seg")))
    job("yue2/song", lambda c: yue.build("upbeat acoustic folk, female vocal, guitar and hand claps",
                                         "[verse]\nMorning light on the harbour wall\nGulls are calling, one and all\n"
                                         "[chorus]\nSing it out, sing it loud\nWe are dancing in the crowd\n",
                                         seconds=20.0, seed=7, prefix=P("yue2/song")))

    # -- 3D ---------------------------------------------------------------------------------------------
    job("3d/hunyuan3d_2.1", lambda c: b3d.hunyuan3d(c.up(F("3d", "3d_hunyuan3d-v2.1_input_image.png")),
                                                    prefix=P("3d/hunyuan3d_2.1")))
    job("3d/pixal3d", lambda c: b3d.pixal3d(c.up(F("3d", "viking_wolf_rune_axe.png")), prefix=P("3d/pixal3d")))
    job("3d/direct3d_axe", lambda c: b3d.direct3d_v3(c.up(F("3d", "viking_wolf_rune_axe.png")),
                                                     c.dep("ideogram-4.6/clay_axe", r"clay_axe_\d+_\.png$"),
                                                     stages=(512,), prefix=P("3d/direct3d_axe")),
        deps=["ideogram-4.6/clay_axe"], assets={"ideogram-4.6/clay_axe": A("3d", "ideogram_clay_axe_1024.png")})
    # -- Comfy Tatami: the image-to-material template on its own sample input, all five maps -------
    job("tatami/sandstone", lambda c: tat.image_to_material(c.up(F("tatami", "stratified_sandstone.png")),
                                                            P("tatami/sandstone")))
    return J


class DryCtx(Ctx):
    """For --validate: real uploads (so LoadImage/LoadVideo combos check out), checked-in
    copies for every dependency."""

    def out(self, key, match=None, i=0):
        asset = self.job.assets.get(key)
        if asset:
            return asset
        raise KeyError("%s: no checked-in copy; validated only in a real run" % key)


def object_info(url):
    with urllib.request.urlopen(url + "/object_info", timeout=120) as r:
        return json.load(r)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--validate", action="store_true", help="build and check every graph; run nothing")
    p.add_argument("--only", help="regex on job keys")
    p.add_argument("--regen", action="store_true", help="feed consumers their producers' fresh outputs")
    p.add_argument("--update-assets", action="store_true", help="with --regen: refresh the checked-in copies")
    p.add_argument("--resume", action="store_true", help="skip jobs that already succeeded")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.update_assets and not a.regen:
        p.error("--update-assets needs --regen")
    js = jobs()
    if a.list:
        for j in js:
            print("%-32s %s" % (j.key, ("<- " + ", ".join(j.deps)) if j.deps else ""))
        return
    import re
    js = [j for j in js if not a.only or re.search(a.only, j.key)]
    fetch()
    c = Comfy()
    print("server %s, output %s, GPU %s" % (c.url, c.host_out, c.gpu_index), flush=True)

    if a.validate:
        ctx = DryCtx(c, {}, subfolder="smoke")
        graphs = {}
        for j in js:  # build (and upload) everything first, so /object_info lists the uploads
            ctx.job = j
            try:
                graphs[j.key] = j.build(ctx)
            except Exception as e:  # noqa: BLE001 -- report and carry on
                graphs[j.key] = e
        oi = object_info(c.url)
        bad = 0
        for j in js:
            g = graphs[j.key]
            errs = ["build failed: %r" % g] if isinstance(g, Exception) else V.validate(g, oi)[0]
            bad += bool(errs)
            print("%-4s %s" % ("FAIL" if errs else "ok", j.key), flush=True)
            for e in errs:
                print("       " + e)
        print("\n%d/%d graphs valid on %s" % (len(js) - bad, len(js), c.url))
        sys.exit(1 if bad else 0)

    rf = os.path.join(RESULTS, "smoke", "results.json")
    res = run_jobs(c, js, rf, lane_no=int(os.environ.get("LANE", 0)), subfolder="smoke",
                   force=not a.resume, regen=a.regen)
    if a.update_assets:
        for j in js:
            for dep, dest in j.assets.items():
                r = res.get(dep, {})
                ext = os.path.splitext(dest)[1]
                outs = [o for o in r.get("outputs", []) if o.endswith(ext) and "_raw_" not in o]
                if r.get("status") == "success" and outs and os.path.exists(outs[0]):
                    shutil.copyfile(outs[0], dest)
                    print("updated %s <- %s" % (os.path.relpath(dest, HERE), outs[0]))
    ok = [j.key for j in js if res.get(j.key, {}).get("status") == "success"]
    print("\n%d/%d passed" % (len(ok), len(js)))
    for j in js:
        if j.key not in ok:
            print("  FAILED/SKIPPED %s" % j.key)
    sys.exit(0 if len(ok) == len(js) else 1)


if __name__ == "__main__":
    main()
