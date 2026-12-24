"""Ming-Image design text-to-image and layer decomposition for ../run.py
(results: <output>/newmodels/m048/{ming,layers}.json).

`ming`: 0.1 vs 0.2 Design t2i on five design prompts, two also on Ideogram 4.6.
`layers`: Design-Layer decompositions of the model card's samples (assets/) and of
designs made by the `ideogram` and `ming` suites. layer_metrics.py scores them.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from jobs import Job, load  # noqa: E402,F401

b = load("ming-image")
ideo = load("ideogram-4.6")
ideo_suites = load("ideogram-4.6", "suites")
INPUTS = os.path.join(HERE, "assets", "fetched")

# ============================================================================ Ming-Image
MING_T2I = {
    "flow_landing": ("Landing page for a productivity app called Flow. Clean minimal design, white background, generous "
                     "whitespace. Top navigation with the wordmark 'Flow' on the left and links Product, Pricing, Docs on "
                     "the right. Centered hero with a bold headline 'Focus without the noise' and a gray subheading 'One "
                     "calm workspace to plan, focus, and finish.' A single purple call-to-action button labeled 'Start "
                     "free'. Below the hero, three feature cards with small icons, soft rounded corners and soft shadows. "
                     "Card 1: title 'Plan your day', body text 'Turn scattered tasks into a clear, realistic plan.' Card 2: "
                     "title 'Focus sessions', body text 'Start a distraction-free session and stay in flow.' Card 3: title "
                     "'See progress', body text 'Know what moved, what slipped, and what comes next.' Modern sans-serif "
                     "typography. Keep every heading and body line short and legible. Render all text exactly as written. "
                     "Do not invent additional copy."),
    "cabin": None,  # the model card's own Figma-style JSON prompt (assets/t2i_four_seasons_cabin_prompt.json)
    "espresso": json.dumps({
        "canvas_settings": {"aspect_ratio": "1:1", "ambient_lighting": "flat even print lighting",
                            "image_style": "clean flat-vector editorial infographic, warm paper texture, rounded geometric sans-serif"},
        "layers": [
            {"description": "Warm off-white paper background with a faint grain.", "coordinates": "cx: 0.500, cy: 0.500, w: 1.000, h: 1.000",
             "hierarchy_and_relation": "Base layer behind everything.", "color_specs": ["#F6EFE4"]},
            {"description": "Title text \"HOW ESPRESSO IS MADE\" in heavy dark-brown uppercase sans-serif, centred.",
             "coordinates": "cx: 0.500, cy: 0.080, w: 0.820, h: 0.070", "hierarchy_and_relation": "Top of the page, above the step row.",
             "color_specs": ["#3B2416"]},
            {"description": "Step card 1, row 1 column 1: a rounded cream card with a flat illustration of coffee cherries on a branch, "
                            "the number \"1\" in an orange circle and the caption \"Harvest\".",
             "coordinates": "cx: 0.180, cy: 0.330, w: 0.280, h: 0.330", "hierarchy_and_relation": "First of three cards in the top row.",
             "color_specs": ["#FFF8EE", "#C2410C", "#7A1F1F", "#3F6212"]},
            {"description": "Step card 2, row 1 column 2: a rounded cream card with a flat illustration of a drum roaster, the number "
                            "\"2\" in an orange circle and the caption \"Roast\".",
             "coordinates": "cx: 0.500, cy: 0.330, w: 0.280, h: 0.330", "hierarchy_and_relation": "Second card in the top row.",
             "color_specs": ["#FFF8EE", "#C2410C", "#57534E"]},
            {"description": "Step card 3, row 1 column 3: a rounded cream card with a flat illustration of a burr grinder, the number "
                            "\"3\" in an orange circle and the caption \"Grind\".",
             "coordinates": "cx: 0.820, cy: 0.330, w: 0.280, h: 0.330", "hierarchy_and_relation": "Third card in the top row.",
             "color_specs": ["#FFF8EE", "#C2410C", "#57534E"]},
            {"description": "Step card 4, row 2 column 1: a wide rounded cream card with a flat illustration of a portafilter being "
                            "tamped, the number \"4\" in an orange circle and the caption \"Tamp\".",
             "coordinates": "cx: 0.300, cy: 0.700, w: 0.420, h: 0.330", "hierarchy_and_relation": "Left card of the bottom row.",
             "color_specs": ["#FFF8EE", "#C2410C", "#3B2416"]},
            {"description": "Step card 5, row 2 column 2: a wide rounded cream card with a flat illustration of an espresso machine "
                            "pouring two streams into a cup, the number \"5\" in an orange circle and the caption \"Extract · 25–30 s\".",
             "coordinates": "cx: 0.700, cy: 0.700, w: 0.420, h: 0.330", "hierarchy_and_relation": "Right card of the bottom row.",
             "color_specs": ["#FFF8EE", "#C2410C", "#3B2416", "#B45309"]},
            {"description": "Footer text \"9 bar · 93 °C · 18 g in, 36 g out\" in small dark-brown sans-serif.",
             "coordinates": "cx: 0.500, cy: 0.940, w: 0.600, h: 0.040", "hierarchy_and_relation": "Bottom of the page, below the cards.",
             "color_specs": ["#3B2416"]}]}, ensure_ascii=False),
    "rgba_sticker": ("RGBA, 4-channel, transparent background. A die-cut sticker of a cute cartoon cactus mascot wearing "
                     "round pink sunglasses and waving, thick white sticker border, flat vector shading."),
    "poster": ideo_suites.IDEO_T2I["poster"]["prompt"],
}


def ming_prompt(n):
    if n == "cabin":
        return open(os.path.join(INPUTS, "ming_t2i_four_seasons_cabin_prompt.json")).read()
    return MING_T2I[n]


# layer decompositions: (job, image source, spec file / authored spec, layers, size)
def _spec(fn):
    return open(os.path.join(INPUTS, fn)).read().strip()


def ming_layer_cases():
    return {
        # the model card's own samples, to validate the graph against their published decompositions
        "xmas": ("ming_christmas_poster_input.png", _spec("ming_christmas_poster_prompt.txt"), 6, (896, 1088)),
        "bbox": ("ming_bbox_input.png", _spec("ming_bbox_prompt.txt"), 6, (1200, 896)),
        "rigging": ("ming_rigging_input.png", _spec("ming_rigging_prompt.txt"), None, (896, 1200)),
        # granularity: the same poster asked for 3 coarse layers instead of the card's 6
        "xmas3": ("ming_christmas_poster_input.png", LAYER_SPEC_XMAS3, 3, (896, 1088)),
        # my own specs on generated designs
        "bluenote": ("ideo/int8_mp/poster", LAYER_SPEC_BLUENOTE, 5, (832, 1248)),
        "espresso": ("ming/t2i_0.2/espresso", LAYER_SPEC_ESPRESSO, 8, (1024, 1024)),
        # bbox mode on a photograph (Ideogram's kitchen still, 1248x704)
        "kitchen": ("ideo/int8_mp/in_kitchen", LAYER_SPEC_KITCHEN, 5, (1248, 704)),
    }


def _layer_spec(layers):
    return ("Decompose this image into %d layers with the following specifications:\n\nNumber of layers: %d\n" % (len(layers), len(layers))
            + "\n".join("Layer %d: %s" % (i + 1, t) for i, t in enumerate(layers)))


LAYER_SPEC_XMAS3 = _layer_spec([
    "All the typography: \"MERRY\" in dark teal serif, \"CHRISTMAS\" in large bold red serif and \"AND HAPPY NEW YEAR\" in "
    "letter-spaced dark teal sans-serif, centred in the lower middle.",
    "All the flat illustrated decorations: the red line-art spiral Christmas tree with stars, the six hanging ornaments on "
    "dotted gold strings, the two pine branches in the top corners, and the holly garland with its red bow under the text.",
    "The soft-focus photographic winter background with frosted pine branches, white bokeh and a row of glitter baubles "
    "along the bottom."])
LAYER_SPEC_BLUENOTE = _layer_spec([
    "The headline \"BLUE NOTE NIGHTS\" in two stacked lines of tall deep-red serif capitals across the top.",
    "The navy date block: \"FRIDAY 14 MARCH · 9 PM\", \"THE HARBOUR ROOM\" and \"TICKETS £12 AT THE DOOR\" in tracked navy "
    "capitals, with the two short navy rules either side of the middle line.",
    "The deep-red silhouette of a double bass player raising a bow, with the double bass, in the middle of the poster.",
    "The tapered deep-red spotlight cone behind the bassist, fading into speckle at its base.",
    "The textured off-white letterpress paper background with its deckled bottom edge."])
LAYER_SPEC_ESPRESSO = _layer_spec([
    "Title text \"HOW ESPRESSO IS MADE\" in heavy dark-brown uppercase sans-serif across the top.",
    "Step card 1 (top left): rounded cream card with coffee cherries, a \"1\" in an orange circle and the caption \"Harvest\".",
    "Step card 2 (top centre): rounded cream card with a drum roaster, a \"2\" in an orange circle and the caption \"Roast\".",
    "Step card 3 (top right): rounded cream card with a burr grinder, a \"3\" in an orange circle and the caption \"Grind\".",
    "Step card 4 (bottom left): wide rounded cream card with a portafilter being tamped, a \"4\" and the caption \"Tamp\".",
    "Step card 5 (bottom right): wide rounded cream card with an espresso machine pouring into a cup, a \"5\" and its caption.",
    "Footer text with the brewing parameters in small dark-brown sans-serif at the bottom.",
    "The warm off-white paper background with faint grain."])


def _bbox(target, box):
    return ("The foreground element at bbox [%d, %d, %d, %d] (normalized 0-999 coordinates on a 1000x1000 scale, xyxy); "
            "target: %s." % (*box, target))


LAYER_SPEC_KITCHEN = _layer_spec([
    _bbox("The white coffee mug", (665, 452, 849, 733)),
    _bbox("The glass water jar", (87, 284, 232, 741)),
    _bbox("The terracotta basil pot", (391, 227, 557, 739)),
    _bbox("The folded magazine", (837, 696, 999, 999)),
    "The remaining background."])


def ming_jobs():
    J = []
    for n in MING_T2I:
        for v in ("0.1", "0.2"):
            J.append(Job("ming/t2i_%s/%s" % (v, n), lambda c, n=n, v=v: b.ming_t2i(ming_prompt(n), v, 2048, 2048,
                                                                                    prefix="m048/ming/t2i_%s_%s" % (v, n)),
                         config="ming_" + v, scene=n, width=2048, height=2048))
    # the same design prompts on Ideogram 4.6 (Magic Prompt), for the text-rendering comparison
    for n in ("flow_landing", "espresso"):
        J.append(Job("ming/ideogram/" + n, lambda c, n=n: ideo.ideogram(ming_prompt(n), 2048, 2048, prefix="m048/ming/ideogram_" + n),
                     config="ideogram46", scene=n, width=2048, height=2048))
    return J


def ming_layer_jobs():
    J = []
    for n, (img, spec, layers, (w, h)) in ming_layer_cases().items():
        if layers is None:
            layers = int(spec.split("Number of layers:")[1].split()[0])
        for v in ("0.1", "0.2"):
            if n == "rigging" and v == "0.1":
                continue  # character rigging is a 0.2 capability
            gen = img.startswith(("ideo/", "ming/"))
            J.append(Job("layers/%s/%s" % (v, n), lambda c, img=img, spec=spec, layers=layers, w=w, h=h, v=v, n=n, gen=gen: b.ming_layers(
                c.up_out(img) if gen else c.up(img), spec, layers, w, h, v, prefix="m048/ming_layers/%s_%s" % (v, n)),
                deps=[img] if gen else [], case=n, version=v, layers=layers, width=w, height=h, spec=spec, source=img))
    return J


SUITES = {"ming": ming_jobs, "layers": ming_layer_jobs}
