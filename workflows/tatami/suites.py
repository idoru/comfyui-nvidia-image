"""Comfy Tatami suites for ../run.py (results: <output>/newmodels/m048/tatami.json).

    python3 workflows/run.py tatami --lane 0

Jobs, in order:
  tex/<name>    MiniMax-H3-Image seamless 2048 px texture from a prompt (image_tatami_t2mat's front end)
  mat/<name>    the five PBR maps of a texture: a generated one (tex/<name>) or a fetched photo
  t2mat/forest  the official text-to-material template in one graph, with its own prompt and seed
  abl/...       ablations: seamless tiling off / on against the input, input resolution, and each
                map alone (per-map time)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from jobs import Job, load  # noqa: E402

b = load("tatami")
INPUTS = os.path.join(HERE, "assets", "fetched")

P = "Seamless tileable texture, flat top-down orthographic view of "
Q = ", even soft lighting, no vignette, no perspective, photorealistic, highly detailed."
# name -> (group, prompt). Groups order the page: natural, built, organic, stylised.
TEXTURES = {
    "cobblestone": ("built", P + "an old wet medieval cobblestone street, rounded granite setts 10 to 15 cm across in grey, "
                    "blue-grey and rust brown, set in dark mud and moss-filled joints, a few puddles in the low gaps" + Q),
    "oak_planks": ("built", P + "a weathered oak plank floor, boards 18 cm wide running vertically with staggered butt joints, "
                   "worn honey and grey-brown finish, open grain, dark knots, nail heads and scuffed edges" + Q),
    "rusty_plate": ("built", P + "a corroded steel plate, flaking teal paint over orange and dark brown rust, a row of "
                    "domed rivets, pitting, streaks and blistered paint edges" + Q),
    "terrazzo": ("built", P + "a polished terrazzo floor, white cement with marble chips 0.5 to 3 cm in terracotta, ochre, "
                 "slate grey and black, a few brass divider strips, a soft satin shine" + Q),
    "tatami": ("built", P + "a woven tatami mat, tightly woven pale green-gold igusa rush in fine parallel rows, a dark "
               "green cloth border along one edge, slight wear and flattening" + Q),
    "knit_wool": ("organic", P + "a chunky cable-knit wool sweater fabric, cream wool, raised cable twists and ribbing, "
                  "visible fibres and fuzz, soft shadows between the stitches" + Q),
    "leather": ("organic", P + "tooled brown saddle leather, a floral carved pattern, dark burnished edges in the cuts, "
                "fine pebbled grain and a row of cream saddle stitching" + Q),
    "forest_moss": ("natural", P + "a damp forest floor, thick green moss cushions, pine needles, small round pebbles, "
                    "fallen twigs and a few brown oak leaves" + Q),
    "cracked_mud": ("natural", P + "dry cracked desert mud, polygonal plates 10 to 30 cm across with curled edges, deep "
                    "dark cracks, pale ochre crust and fine dust" + Q),
    "lava_crust": ("natural", P + "cooling volcanic lava, black glassy crust plates split by glowing orange-red molten "
                   "cracks, rough vesicular rock texture" + Q),
    "cracked_ice": ("natural", P + "a frozen lake surface, clear dark blue-green ice with white fracture lines, trapped "
                    "air bubbles and a thin dusting of frost" + Q),
    "scifi_panels": ("stylised", P + "a science-fiction spaceship hull, interlocking grey metal panels with recessed "
                     "seams, vents, bolts, hatches, yellow-black hazard stripes and small cyan glowing light strips" + Q),
    "dragon_scales": ("stylised", P + "fantasy dragon skin, overlapping armoured scales 3 to 6 cm across in deep emerald "
                      "with iridescent purple-bronze edges, ridged and slightly worn" + Q.replace("photorealistic", "fantasy art")),
    "handpainted_stone": ("stylised", P + "a hand-painted stylised stone tile floor in the style of an anime fantasy game, "
                          "chunky irregular flagstones with bold dark outlines, flat painted highlights, warm beige, "
                          "lavender shadow tones and grass tufts in the gaps" + ", even lighting, no vignette, no perspective, "
                          "hand-painted game texture."),
    "clockwork": ("stylised", P + "a surreal floor made of tightly packed brass pocket watches and clock faces of many "
                  "sizes, interlocking gears and springs filling the gaps, some faces melting" + Q),
    # hard cases: baked lighting, and a picture that is not a texture at all
    "raking_light_slate": ("hard", P + "rough dark slate flagstones lit by harsh low raking sunlight from the left, long hard "
                           "black shadows in every crack and chip, bright sunlit edges, photorealistic, highly detailed."),
    "street_perspective": ("hard", "A photo of a narrow wet cobblestone street receding into the distance between old stone "
                           "houses, eye-level perspective, late afternoon sun, photorealistic."),
}
NO_SEAM = {"street_perspective"}  # not a texture: generated and estimated without tiling
# fetched photos: name -> (file, tiles?)
PHOTOS = {"sandstone": ("stratified_sandstone.png", True),   # the template's own input
          "brick_photo": ("patina_brick_wall.jpg", False),   # a real photo: does not tile
          "fur": ("texture_fur.png", True)}


def tatami_jobs():
    T, J = [], []
    for name, (group, prompt) in TEXTURES.items():
        tiles = name not in NO_SEAM
        T.append(Job("tex/" + name, lambda c, prompt=prompt, name=name, tiles=tiles: b.texture(
            prompt, "tatami/tex_" + name, seamless=tiles, width=1344 if not tiles else None, height=768 if not tiles else None),
            group=group, prompt=prompt, kind="texture", seamless=tiles))
        J.append(Job("mat/" + name, lambda c, name=name, tiles=tiles: b.image_to_material(
            c.dep("tex/" + name), "tatami/mat_" + name, seamless=tiles),
            deps=["tex/" + name], group=group, kind="material", source="tex/" + name, seamless=tiles))
    for name, (f, tiles) in PHOTOS.items():
        J.append(Job("mat/" + name, lambda c, f=f, name=name, tiles=tiles: b.image_to_material(
            c.up(f), "tatami/mat_" + name, seamless=tiles), group="photo", kind="material", source=f, seamless=tiles))
    J = T + J  # every texture first, so the H3-Image and Qwen-Image-Edit models swap once
    J.append(Job("t2mat/forest", lambda c: b.text_to_material(prefix="tatami/t2mat_forest"), group="template",
                 kind="t2mat", prompt=b.T2MAT_PROMPT))
    # ablations
    J.append(Job("abl/sandstone_noseam", lambda c: b.image_to_material(
        c.up("stratified_sandstone.png"), "tatami/abl_sandstone_noseam", seamless=False), kind="ablation", ab="seamless off"))
    J.append(Job("abl/brick_photo_seam", lambda c: b.image_to_material(
        c.up("patina_brick_wall.jpg"), "tatami/abl_brick_photo_seam", seamless=True), kind="ablation", ab="seamless on"))
    for name in ("sandstone", "cobblestone", "scifi_panels"):
        for side in (1024, 4096):
            src = (lambda c: c.up("stratified_sandstone.png")) if name == "sandstone" else (lambda c, n=name: c.dep("tex/" + n))
            J.append(Job("abl/%s_%d" % (name, side), lambda c, src=src, name=name, side=side: b.image_to_material(
                src(c), "tatami/abl_%s_%d" % (name, side), resize=side),
                deps=[] if name == "sandstone" else ["tex/" + name], kind="ablation", ab="input %d px" % side, base=name))
    for m in b.MAPS:
        J.append(Job("abl/map_" + m, lambda c, m=m: b.image_to_material(
            c.up("stratified_sandstone.png"), "tatami/abl_map_" + m, maps=(m,)), kind="ablation", ab="only " + m))
    return J


SUITES = {"tatami": tatami_jobs}
