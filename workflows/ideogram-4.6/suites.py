"""Ideogram 4.6 experiments for ../run.py (results: <output>/newmodels/m048/ideogram.json).

Text-to-image with and without Magic Prompt, bf16 vs int8, palette control, a
five-step edit chain, and clay renders (the Direct3D-V3 conditioning images).
The in_* stills are inputs for the BiRefNet, Ming layers, PAN2, Wan-Animate-2 and
Direct3D-V3 suites, made here so the whole round is reproducible.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from jobs import Job, load  # noqa: E402,F401

b = load("ideogram-4.6")
INPUTS = os.path.join(HERE, "assets")
AXE = os.path.join(os.path.dirname(HERE), "3d", "assets", "fetched", "viking_wolf_rune_axe.png")

# ============================================================================ Ideogram 4.6
IDEO_T2I = {
    "poster": dict(w=1024, h=1536, prompt=(
        "Vintage letterpress concert poster for a jazz night. Across the top, the headline \"BLUE NOTE NIGHTS\" in tall "
        "condensed red serif capitals. In the middle, a stylized silhouette of a double bass player under a single cone "
        "of spotlight. At the bottom, three lines of smaller navy text: \"FRIDAY 14 MARCH · 9 PM\", \"THE HARBOUR ROOM\", "
        "\"TICKETS £12 AT THE DOOR\". Off-white textured paper, two-colour print in deep red and navy with slight ink "
        "misregistration.")),
    "fisherman": dict(w=1536, h=1152, prompt=(
        "Photograph of an elderly fisherman in a worn navy wool sweater sitting on an upturned wooden crate on a stone "
        "harbour quay at dawn, mending an orange fishing net draped across his knees. Small wooden fishing boats are "
        "moored behind him, two gulls stand on iron bollards, soft overcast morning light.")),
    "menu": dict(w=1152, h=1536, prompt=(
        "A café chalkboard menu hand-lettered in white and pastel chalk, titled \"THE CORNER CUP\". Three sections with "
        "prices: COFFEE — \"Flat White 3.40\", \"Cortado 3.10\", \"Oat Latte 3.80\"; TEA — \"Earl Grey 2.60\", "
        "\"Sencha 2.90\", \"Chai Latte 3.50\"; PASTRIES — \"Almond Croissant 3.20\", \"Cardamom Bun 2.95\", "
        "\"Lemon Tart 3.60\". Small chalk doodles of a steaming cup and a croissant, wooden frame, café wall behind.")),
    "product": dict(w=1024, h=1024, prompt=(
        "Studio product photograph of a minimalist amber glass serum bottle with a white dropper cap standing on a "
        "travertine stone block next to a sprig of eucalyptus, soft directional light, gentle shadow, seamless backdrop.")),
    # inputs for the other models, made with Ideogram so the whole page is reproducible
    "in_curly_hair": dict(w=1152, h=1536, prompt=(
        "Photograph of a young woman with a huge cloud of tight curly hair backlit by the sun, wisps of hair glowing, "
        "standing on a busy city street with colourful bokeh behind her, waist-up, laughing.")),
    "in_bicycle": dict(w=1536, h=1152, prompt=(
        "Photograph of a vintage steel road bicycle with thin spokes leaning against a chain-link fence in a park, "
        "late afternoon light, grass and trees visible through the fence mesh.")),
    "in_gecko": dict(w=1536, h=1152, prompt=(
        "Macro wildlife photograph of a mossy leaf-tailed gecko perfectly camouflaged on lichen-covered tree bark, "
        "its body pressed flat against the trunk, skin texture and fringes matching the moss and lichen.")),
    "in_perfume": dict(w=1152, h=1536, prompt=(
        "Product photograph of a faceted clear glass perfume bottle half filled with pale pink liquid and a gold cap, "
        "on a rippled silk cloth, light refracting through the glass, the background visible through the bottle.")),
    "in_samoyed": dict(w=1536, h=1152, prompt=(
        "Photograph of a fluffy white samoyed dog sitting in long summer grass, fur blowing in the wind, "
        "wildflowers around, soft evening light.")),
    "in_kitchen": dict(w=1248, h=704, prompt=(
        "Photograph of a kitchen counter, eye level: a clear glass jug full of water on the left, a potted basil plant "
        "in a terracotta pot in the middle, a white ceramic mug on the right, a wooden chopping board behind; a "
        "person's right hand rests on the counter next to the jug. Soft window light from the left.")),
    "in_raincoat_girl": dict(w=1024, h=1536, prompt=(
        "Full-body 3D animated-film character of a cheerful girl about ten years old in a bright yellow raincoat, red "
        "rubber boots and a teal backpack, standing straight facing the camera with arms relaxed at her sides, "
        "plain light grey studio background, soft even lighting.")),
    "in_suit_man": dict(w=1024, h=1536, prompt=(
        "Full-body studio photograph of a man in his thirties in a tailored charcoal three-piece suit and white "
        "sneakers, standing straight facing the camera with arms relaxed at his sides, plain warm grey backdrop.")),
    "in_helmet": dict(w=1024, h=1024, prompt=(
        "Product photograph of an antique brass and copper deep-sea diving helmet with riveted seams, three round "
        "glass portholes with cage grilles and bolted shoulder plate, three-quarter front view, centred, plain white "
        "background, soft studio light.")),
}

# multi-step edit chain on the fisherman (each step edits the previous step's snapped-back output)
IDEO_CHAIN = [
    ("e1_raincoat", "Change his navy sweater to a bright yellow oilskin raincoat. Keep his face, pose, the net and the "
                    "harbour exactly the same."),
    ("e2_cat", "Add a small grey tabby cat sitting on the quay next to the crate, looking up at the net."),
    ("e3_bluehour", "Change the time of day to blue hour: deep blue sky, warm lights on in the boats and along the "
                    "quay, a warm lantern on the crate lighting his face. Keep everything else the same."),
    ("e4_lettering", "Paint the name \"MORNING STAR\" in white capital letters on the bow of the nearest boat."),
    ("e5_cleanup", "Remove the gulls and the iron bollards from the quay; keep everything else unchanged."),
]

CLAY = ("Turn this into a plain matte white clay sculpture render: remove all colour, paint and texture, keep exactly "
        "the same viewpoint, framing, silhouette and proportions, keep every carved groove, edge, rivet and engraving "
        "as real geometry, soft even studio lighting on a plain light grey background.")

PALETTES = {"navy_sand": ["#1B3A4B", "#E8D5B7", "#C9A66B", "#F5F1EA"],
            "pink_sage": ["#F2C6D0", "#FFFFFF", "#7A9E7E", "#D98BA0"]}


PRODUCT_STYLE = {"aesthetics": "clean minimalist premium skincare advertising, calm and airy",
                 "lighting": "soft directional studio key light from the upper left, gentle falloff shadow",
                 "photo": "100mm macro lens, f/8, eye-level, tack sharp product",
                 "medium": "photograph"}


def _with_palette(caption, colors):
    """Insert a style_description (guide key order: aesthetics, lighting, photo, medium, color_palette)
    after high_level_description. The Magic Prompt captions carry none, so every palette variant gets the
    same style text, and only color_palette differs; colors=None renders the style without a palette."""
    c = json.loads(caption)
    style = dict(PRODUCT_STYLE, **({"color_palette": colors} if colors else {}))
    out = {}
    for k, v in c.items():
        if k == "style_description":
            continue
        out[k] = v
        if k == "high_level_description":
            out["style_description"] = style
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def ideogram_jobs():
    J = []
    for n, p in IDEO_T2I.items():
        J.append(Job("ideo/int8_mp/" + n, lambda c, p=p, n=n: b.ideogram(p["prompt"], p["w"], p["h"], prefix="m048/ideogram/int8_mp_" + n),
                     config="int8_mp", scene=n, width=p["w"], height=p["h"]))
    for n in ("poster", "fisherman", "menu", "product"):
        p = IDEO_T2I[n]
        J.append(Job("ideo/int8_raw/" + n, lambda c, p=p, n=n: b.ideogram(p["prompt"], p["w"], p["h"], magic=False, prefix="m048/ideogram/int8_raw_" + n),
                     config="int8_raw", scene=n, width=p["w"], height=p["h"]))
        J.append(Job("ideo/bf16_mp_cap/" + n, lambda c, p=p, n=n: b.ideogram(None, p["w"], p["h"], caption=c.text("ideo/int8_mp/" + n), model="bf16",
                                                                            prefix="m048/ideogram/bf16_mp_cap_" + n),
                     deps=["ideo/int8_mp/" + n], config="bf16_mp_cap", scene=n, width=p["w"], height=p["h"]))
    for pal, colors in dict(none=None, **PALETTES).items():
        J.append(Job("ideo/palette/" + pal, lambda c, colors=colors, pal=pal: b.ideogram(
            None, 1024, 1024, caption=_with_palette(c.text("ideo/int8_mp/product"), colors), prefix="m048/ideogram/palette_" + pal),
            deps=["ideo/int8_mp/product"], config="palette", scene="product", palette=colors, width=1024, height=1024))
    prev = "ideo/int8_mp/fisherman"
    for k, instr in IDEO_CHAIN:
        key = "ideo/chain/" + k
        J.append(Job(key, lambda c, prev=prev, instr=instr, k=k: b.ideogram(
            instr, 1536, 1152, refs=[c.up_out(prev, r"^(?!.*_raw_)")], prefix="m048/ideogram/chain_" + k),
            deps=[prev], config="chain", step=k, instruction=instr, width=1536, height=1152))
        prev = key
    for src, key in (("viking_wolf_rune_axe.png", "clay_axe"), (None, "clay_helmet")):
        if src:
            J.append(Job("ideo/" + key, lambda c, src=src, key=key: b.ideogram(CLAY, 1024, 1024, refs=[c.up(AXE)], prefix="m048/ideogram/" + key),
                         config="clay", width=1024, height=1024))
        else:
            J.append(Job("ideo/" + key, lambda c, key=key: b.ideogram(CLAY, 1024, 1024, refs=[c.up_out("ideo/int8_mp/in_helmet")],
                                                                    prefix="m048/ideogram/" + key),
                         deps=["ideo/int8_mp/in_helmet"], config="clay", width=1024, height=1024))
    # the helmet's seed-42 edit left the bronze untouched (its background already matches, so the only change is
    # material); how seed-dependent is that?
    for sd in (1, 2, 3):
        J.append(Job("ideo/clay_helmet_s%d" % sd, lambda c, sd=sd: b.ideogram(CLAY, 1024, 1024, refs=[c.up_out("ideo/int8_mp/in_helmet")],
                                                                          seed=sd, mp_seed=sd, prefix="m048/ideogram/clay_helmet_s%d" % sd),
                     deps=["ideo/int8_mp/in_helmet"], config="clay_seed", seed=sd, width=1024, height=1024))
    return J


SUITES = {"ideogram": ideogram_jobs}
