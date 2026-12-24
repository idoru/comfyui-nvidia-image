#!/usr/bin/env python3
"""Benchmark HyperFlow H3 Flash against native MiniMax-H3 on the same prompts and seeds.

    python3 bench.py [--only CONFIG[,CONFIG]] [--res 864x480,1344x768]

Results accumulate in $OUT/results.json (default output/newmodels/hyperflow);
finished entries are skipped, so the script can be re-run to resume. Each
config starts with /free and one cold run (model load included, recorded as
"cold"); every prompt is then run warm.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "workflows", "lib"))
sys.path.insert(0, os.path.join(REPO, "workflows", "minimax-h3"))
from comfy_client import Comfy  # noqa: E402
from lanes import RESULTS  # noqa: E402
import build_workflow as h3  # noqa: E402  (minimax-h3)
sys.path.insert(0, HERE)
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("flash", os.path.join(HERE, "build_workflow.py"))
flash = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flash)

ASSETS = os.path.join(REPO, "workflows", "minimax-h3", "assets")

PROMPTS = {
    "ocean": "A calm ocean wave rolling onto a sandy beach at midday. Sound of surf.",
    "cafe": "Naturalistic 35mm film, warm afternoon window light. One continuous medium two-shot in a small neighbourhood cafe: a woman in her sixties with short grey hair and a man in his thirties in a denim jacket sit across a wooden table with two cups of coffee. She tells him a story with lively hand gestures; he listens, then laughs and leans back in his chair. The camera holds steady.\nAudio: her voice telling the story in English, his laugh, quiet cafe murmur and clinking cups.",
    "crosswalk": "Handheld documentary footage at a busy city crosswalk at dusk, neon signs reflecting on wet asphalt. Dozens of pedestrians with umbrellas cross in both directions, a cyclist weaves between them, and a small child holds a parent's hand. The camera tracks slowly sideways along the kerb.\nAudio: steady rain, footsteps, passing traffic, a distant tram bell.",
    "potter": "Natural-light documentary portrait photography, fine grain. A woman in her forties with curly dark hair tied back and a clay-spattered linen apron sits at a potter's wheel in a sunlit workshop, shaping a bowl with wet hands; shelves of glazed pots behind her. The camera is static.\nAudio: the soft hum of the wheel, birds outside.",
    "fox": "Wildlife documentary footage, telephoto lens, overcast winter light. A red fox trots through deep fresh snow between birch trunks, stops, cocks its head toward a sound under the snow, then leaps high and dives head-first into the drift. The camera pans to follow it.\nAudio: crunching snow, the fox's quick breath, light wind in bare branches.",
    "wok": "Cinematic close-up in a busy restaurant kitchen at night. A chef tosses vegetables in a flaming wok; the flames flare up orange, the vegetables arc through the air and land back in the pan. Steam and smoke drift through the warm light above the pass. The camera holds steady.\nAudio: loud sizzling, the roar of the gas burner, clanging pans, a distant call of 'service!'.",
    "drummer": "Live concert footage, a small smoky jazz club lit by a single warm spotlight. A drummer in a white shirt plays a fast brushed solo on a snare and ride cymbal, sweat on his forehead, then finishes with a crisp rimshot and grins at the audience. The camera slowly dollies in.\nAudio: brushed snare, shimmering ride cymbal, the final rimshot, scattered applause and a whistle.",
    # style coverage (2026-12): non-photographic looks
    "anime": "2D hand-drawn anime, cel-shaded characters over painted watercolor backgrounds, summer afternoon light. A high-school girl in a white sailor uniform rides a bicycle down a steep coastal road toward the sea, her red scarf and short black hair streaming behind her; towering cumulus clouds over a glittering blue ocean, a small train crossing a bridge in the distance. The camera tracks alongside her, then she lifts one hand off the handlebar and smiles.\nAudio: loud cicadas, the ticking of the bicycle chain, rushing wind, a distant railway crossing bell.",
    "surreal": "Surreal dreamlike film, soft pastel light and long hard shadows. A giant orange goldfish swims slowly through the open air above a vast desert of white sand, where a grand piano stands alone; its keys press down by themselves and each note releases a floating soap bubble that drifts upward. A doorway frame with no walls stands in the dunes, and through it a sliver of ocean is visible. The camera slowly circles the piano.\nAudio: slow solo piano notes with long echoes, a soft underwater hum, gentle wind over sand.",
    "fantasy": "High-fantasy cinematic shot, misty golden-hour light filtering through an ancient forest of giant glowing blue mushrooms. A knight in weathered silver armour with a long green cloak rides a white horse along a mossy path toward a stone archway; as she approaches, runes carved into the arch flare to life one by one with amber light and sparks drift upward. Fireflies hover in the mist. The camera slowly pushes in behind the rider.\nAudio: hooves on soft moss, clinking armour, a low ethereal choir hum, the crackle of awakening magic.",
    "scifi": "Science-fiction cinematic footage, a neon megacity at night in heavy rain. A sleek battered cargo starship lifts off from a rain-slick landing pad on a skyscraper roof; its four thrusters ignite with blue-white flame, blasting spray and steam across the pad as warning lights spin orange. Holographic billboards glow in the haze between towers and flying cars stream past. The camera tilts up to follow the ship as it climbs.\nAudio: a rising deep engine whine, roaring thrusters, pounding rain, distant sirens and a robotic announcement.",
}
SARYCHEV = "Orbital documentary photography from low Earth orbit, hard raking sunlight from the left, deep indigo ocean, high dynamic range, fine photographic grain. One continuous shot: the camera pushes slowly and steadily in toward the erupting island until the boiling grey ash column and the smooth white pileus cap stretched over its head fill the frame. The ash keeps boiling upward the whole time.\nAudio: a low continuous rumble with distant subsonic booms under thin high wind."

SEED = 20261106

# name -> (kind, params)
CONFIGS = {
    "h3": ("h3", {}),
    "flash6": ("flash", {"steps": 6, "quant": "Q8_0"}),
    "flash4": ("flash", {"steps": 4, "quant": "Q8_0"}),
    "flash8": ("flash", {"steps": 8, "quant": "Q8_0"}),
    "flash6_q4": ("flash", {"steps": 6, "quant": "Q4_K_M"}),
}
# (scene id, prompt, width, height, first, last, configs)
SCENES = [(k, v, 864, 480, None, None, list(CONFIGS)) for k, v in PROMPTS.items()]
SCENES += [
    ("i2v_sarychev", SARYCHEV, 704, 576, "h3_i2v_sarychev_704x576.png", None, list(CONFIGS)),
    ("flf2v_sarychev", SARYCHEV, 704, 576, "h3_i2v_sarychev_704x576.png",
     "h3_flf2v_sarychev_pushin_704x576.png", list(CONFIGS)),
    ("hd_crosswalk", PROMPTS["crosswalk"], 1344, 768, None, None, ["h3", "flash6"]),
    ("hd_fox", PROMPTS["fox"], 1344, 768, None, None, ["h3", "flash6"]),
    ("hd_wok", PROMPTS["wok"], 1344, 768, None, None, ["h3", "flash6"]),
]


def make(cfg, scene, prefix):
    sid, prompt, w, hgt, first, last, _ = scene
    kind, params = CONFIGS[cfg]
    if kind == "h3":
        mode = "i2v" if first else "t2v"
        return h3.build(prompt, SEED, width=w, height=hgt, length=124, steps=20,
                        filename_prefix=prefix, mode=mode, first_frame=first, last_frame=last)
    return flash.build(prompt, SEED, width=w, height=hgt, length=124, filename_prefix=prefix,
                       first_frame=first, last_frame=last, **params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma list of configs")
    ap.add_argument("--scenes", default=None, help="comma list of scene ids")
    ap.add_argument("--out", default=os.path.join(RESULTS, "hyperflow"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    resf = os.path.join(a.out, "results.json")
    results = json.load(open(resf)) if os.path.exists(resf) else {}
    c = Comfy()
    for f in ("h3_i2v_sarychev_704x576.png", "h3_flf2v_sarychev_pushin_704x576.png"):
        c.upload(os.path.join(ASSETS, f))

    cfgs = a.only.split(",") if a.only else list(CONFIGS)
    scenes = [s for s in SCENES if not a.scenes or s[0] in a.scenes.split(",")]
    for cfg in cfgs:
        todo = [s for s in scenes if cfg in s[6] and "%s/%s" % (cfg, s[0]) not in results]
        if not todo:
            continue
        cold_key = "%s/_cold" % cfg
        if cold_key not in results:
            c.free()
            # cold = model load + a throwaway prompt/seed, so nothing it computes
            # (text conditioning included) is served from cache to the measured runs
            s = todo[0]
            wf = make(cfg, s, "newmodels/hyperflow/_cold/%s_%s" % (cfg, s[0]))
            wf["15"]["inputs"]["noise_seed"] = SEED + 1
            wf["104"]["inputs"]["prompt"] = "Warm-up shot: " + wf["104"]["inputs"]["prompt"]
            r = c.run(wf)
            r["scene"] = s[0]
            results[cold_key] = r
            json.dump(results, open(resf, "w"), indent=1)
            print("COLD %-10s %-16s %s exec=%ss peak=%s" % (cfg, s[0], r["status"], r["exec_s"],
                                                            r["peak_vram_mib"]), flush=True)
        for s in todo:
            key = "%s/%s" % (cfg, s[0])
            r = c.run(make(cfg, s, "newmodels/hyperflow/%s/%s" % (cfg, s[0])))
            r.update(scene=s[0], config=cfg, width=s[2], height=s[3])
            results[key] = r
            json.dump(results, open(resf, "w"), indent=1)
            print("%-10s %-16s %s exec=%ss peak=%s %s" % (cfg, s[0], r["status"], r["exec_s"],
                  r["peak_vram_mib"], r.get("error") or ""), flush=True)


if __name__ == "__main__":
    main()
