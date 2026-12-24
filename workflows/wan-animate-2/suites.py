"""Wan-Animate-2 (LoRA vs distilled) for ../run.py (results: <output>/newmodels/m048/wan.json).

The two official template pairs, plus two Ideogram 4.6 characters (suite
`ideogram`) on the same driving videos.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from jobs import Job, load  # noqa: E402,F401

b = load("wan-animate-2")
INPUTS = os.path.join(HERE, "assets", "fetched")

# ============================================================================ Wan-Animate-2
WAN_PAIRS = {
    # the two official template pairs, with their own prompts
    "mech_girl": ("pink_hair_mech_arms_ref.png", "street_dance_drive.mp4",
                  "Character Description: Cartoon character lost\nBackground description: The background is an empty white room",
                  "A girl doing energetic street dance with rhythmic steps and dynamic arm gestures, background stationary\n"),
    "doll": ("ref_doll_realistic.png", "drive_doll_street_dance.mp4",
             "Character appearance description: A realistic premium collectible action figure of a male street dancer, "
             "lifelike matte vinyl and resin material with realistic skin-like paint finish, detailed fabric folds on a "
             "black hoodie, dark cargo pants, white sneakers, subtle articulated joints, premium designer toy "
             "craftsmanship, standing in a relaxed confident pose facing the camera, full body from head to toe.\n"
             "Background description: rainy neon-lit city street corner at night, wet asphalt reflecting purple-blue "
             "and red neon signs, light mist, cinematic night photography.",
             "A man doing energetic street dance with popping body waves and fast spinning moves, rain falling around him."),
    # Ideogram-made characters on the same two drivers
    "raincoat_girl": ("ideo/int8_mp/in_raincoat_girl", "street_dance_drive.mp4",
                      "Character Description: a cheerful 3D animated-film girl about ten years old in a bright yellow "
                      "raincoat, red rubber boots and a teal backpack.\nBackground description: an empty light grey studio.",
                      "A girl doing energetic street dance with rhythmic steps and dynamic arm gestures, background stationary"),
    "suit_man": ("ideo/int8_mp/in_suit_man", "drive_doll_street_dance.mp4",
                 "Character Description: a man in his thirties in a tailored charcoal three-piece suit and white sneakers.\n"
                 "Background description: a plain warm grey studio backdrop.",
                 "A man doing energetic street dance with popping body waves and fast spinning moves."),
}


def wan_jobs():
    J = []
    for n, (ref, drv, character, motion) in WAN_PAIRS.items():
        deps = [ref] if ref.startswith("ideo/") else []
        for variant in ("lora", "distill"):
            J.append(Job("wan/%s/%s" % (variant, n), lambda c, ref=ref, drv=drv, character=character, motion=motion, variant=variant, n=n:
                         b.wan_animate2(c.up_out(ref) if ref.startswith("ideo/") else c.up(ref), c.up(drv), character, motion,
                                        variant, prefix="m048/wan_animate2/%s_%s" % (variant, n)),
                         deps=deps, variant=variant, pair=n, driver=drv, character=character, motion=motion))
    return J


SUITES = {"wan": wan_jobs}
