#!/usr/bin/env python3
"""PAN2 world-state captions, authored by Claude (Opus 5.5) acting as PAN2's "conceptual reasoner".

PAN2's diffusion backbone reads a structured seven-key caption, not free text; IFM's
pan-prompt-rewriter skill (github.com/ifm-ai/PAN2, inference/pan-prompt-rewriter)
holds the policy. These follow that policy by hand: start frame viewed before
writing (I2V), one continuous shot, timed events with contained actions bound to
subject IDs, and the fixed generic negative attached unchanged apart from its three
duration fields. Token counts were not measured with the production tokenizer
(unverified drafts, in the skill's terms); all are well under the 1,480 soft limit.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NEG_TEMPLATE = open(os.path.join(HERE, "pan2_generic_negative.txt")).read().strip()


def negative(seconds):
    s = ("%g" % seconds)
    return NEG_TEMPLATE.replace("{duration_sec}", s)


def ser(caption):
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


Q = lambda: {"video_quality": "Sharp, natural detail with stable geometry and clean motion.",  # noqa: E731
             "text_logos_overlays": None, "artifacts": None}

CAPTIONS = {}

# ---------------------------------------------------------------- I2V: walk across the plaza (template input, 16:9 crop)
CAPTIONS["plaza_walk"] = {
    "image": "pan2_plaza_16x9.png",
    "request": "The camera moves forward at walking pace across the plaza toward the glass building, passing "
               "the lit bench; people keep walking and the seated woman stays on the bench.",
    "caption": {
        "video_style": "Photorealistic architectural visualization in one uninterrupted continuous shot.",
        "lighting": "Blue-hour dusk: cool even sky light, warm interior glow through the glass building's ground "
                    "floor, and warm LED strips glowing under the stone benches and at the column bases.",
        "perspective_view": "Eye-level view from the plaza under the curved slatted canopy, looking toward the "
                            "stepped glass building; the camera advances steadily along the paving.",
        "subjects_lifecycle": [
            {"subject_id": "<|Subject1|>", "display_name": "Seated woman",
             "subject_attribute": "Woman with long dark hair in a dark jacket, sitting on the near lit stone bench."},
            {"subject_id": "<|Subject2|>", "display_name": "Pedestrians",
             "subject_attribute": "Scattered people in dark casual clothing walking and standing across the plaza."},
        ],
        "init_frame_visual_description":
            "A wide pale stone plaza at dusk. On the left stands a stepped, terraced building clad in vertical "
            "frosted-glass fins, its glazed ground floor glowing warm with people inside. On the right, massive "
            "tapered concrete columns rise into a sweeping canopy of thin curved timber-and-concrete slats that "
            "arches over the top of the frame. A long low granite bench with a warm under-glow sits in the "
            "middle foreground, a woman with long dark hair seated on its far end facing the building. Small "
            "groups of pedestrians stand at the left edge and walk near the building entrance; trees line the "
            "plaza beyond the columns. The paving is a grid of large grey stone slabs catching soft reflections.",
        "events": [
            {"event_index": 0, "time_range_sec": "0 to 2.5",
             "event_description": "The camera starts walking forward across the paving; the lit bench and the "
                                  "seated woman slide toward the right edge and grow larger while the stone grid "
                                  "lines stream under the lower frame. Pedestrians near the entrance continue "
                                  "walking left and right in front of the glowing glass ground floor.",
             "camera_motion": [{"time_range_sec": "0 to 2.5", "camera_motion": ["dolly_forward"]}],
             "contained_actions": [
                 {"time_range_sec": "0 to 2.5", "action": "<|Subject1|> sits still on the bench, turning her head slightly toward the building."},
                 {"time_range_sec": "0 to 2.5", "action": "<|Subject2|> walk at an ordinary pace across the plaza near the entrance."}]},
            {"event_index": 1, "time_range_sec": "2.5 to 5",
             "event_description": "The camera passes the bench, which leaves the frame at the right with the "
                                  "woman still seated on it; the near canopy edge slides out over the top of the "
                                  "frame and the stepped glass building fills more of the view, its terraces and "
                                  "lit windows growing as the entrance comes closer.",
             "camera_motion": [{"time_range_sec": "2.5 to 5", "camera_motion": ["dolly_forward"]}],
             "contained_actions": [
                 {"time_range_sec": "2.5 to 5", "action": "<|Subject2|> keep crossing in front of the building; two people walk out of the entrance onto the plaza."}]},
        ],
        "quality": Q(),
    },
}

# ---------------------------------------------------------------- T2V: domino chain (cause and effect)
CAPTIONS["dominoes"] = {
    "image": None,
    "request": "A finger tips the first of a curved line of wooden dominoes on a table; the chain topples "
               "around a coffee cup and the last domino knocks over a small paper flag.",
    "caption": {
        "video_style": "Realistic tabletop macro footage in one uninterrupted continuous shot.",
        "lighting": "Soft daylight from a window at the left, gentle shadows to the right, warm wood tones.",
        "perspective_view": "Three-quarter high angle about forty centimetres above a light oak table, framing "
                            "the whole curved domino line; the camera holds still.",
        "subjects_lifecycle": [
            {"subject_id": "<|Subject1|>", "display_name": "Index finger",
             "subject_attribute": "A person's right hand entering from the lower left, short clean nails."},
            {"subject_id": "<|Subject2|>", "display_name": "Domino chain",
             "subject_attribute": "About thirty plain natural-wood dominoes standing on edge in an S-curve, "
                                  "evenly spaced about two centimetres apart."},
            {"subject_id": "<|Subject3|>", "display_name": "Paper flag",
             "subject_attribute": "A small red paper flag on a toothpick stuck in a lump of grey clay at the end of the line."},
        ],
        "init_frame_visual_description":
            "A light oak tabletop with fine grain. A line of upright natural-wood dominoes starts near the lower "
            "left, curves around a white ceramic coffee cup in the middle of the table, and ends at the upper "
            "right just before a small red paper flag standing in a lump of grey clay. All dominoes stand upright "
            "and evenly spaced. A right hand rests at the lower left edge with its index finger extended toward "
            "the first domino. Window light falls from the left, casting short soft shadows to the right of each "
            "domino.",
        "events": [
            {"event_index": 0, "time_range_sec": "0 to 1",
             "event_description": "The index finger moves forward and lightly pushes the top of the first "
                                  "domino, which tips away from it and strikes the second.",
             "camera_motion": [{"time_range_sec": "0 to 1", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "0 to 0.6", "action": "<|Subject1|> pushes the top edge of the first domino forward with the fingertip and withdraws."},
                 {"time_range_sec": "0.5 to 1", "action": "<|Subject2|> first domino falls forward onto the second."}]},
            {"event_index": 1, "time_range_sec": "1 to 4",
             "event_description": "The fall travels along the line at a steady pace: each domino tips and lands "
                                  "on the next, the wave of falling pieces bending around the coffee cup without "
                                  "touching it. Fallen dominoes lie overlapped like shingles behind the advancing "
                                  "front while the pieces ahead remain upright until reached.",
             "camera_motion": [{"time_range_sec": "1 to 4", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "1 to 4", "action": "<|Subject2|> topple one after another along the S-curve, leaving a row of overlapping fallen pieces."}]},
            {"event_index": 2, "time_range_sec": "4 to 5",
             "event_description": "The last domino falls against the paper flag's toothpick; the flag tilts over "
                                  "and its clay base slides a few millimetres, leaving the flag leaning on the table.",
             "camera_motion": [{"time_range_sec": "4 to 5", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "4 to 4.4", "action": "<|Subject2|> last domino falls and hits the toothpick of the flag."},
                 {"time_range_sec": "4.2 to 5", "action": "<|Subject3|> tips over and comes to rest leaning on the tabletop."}]},
        ],
        "quality": Q(),
    },
}

# ---------------------------------------------------------------- T2V: robot arm stacking (robotics use case)
CAPTIONS["robot_stack"] = {
    "image": None,
    "request": "A small white robot arm on a lab bench picks up a red cube and stacks it on a blue cube, then "
               "returns to its home pose.",
    "caption": {
        "video_style": "Realistic robotics lab footage in one uninterrupted continuous shot.",
        "lighting": "Even overhead fluorescent light with a soft fill, neutral white balance, crisp shadows under the cubes.",
        "perspective_view": "Fixed side three-quarter view at bench height, about one metre away, framing the "
                            "whole arm and both cubes.",
        "subjects_lifecycle": [
            {"subject_id": "<|Subject1|>", "display_name": "Robot arm",
             "subject_attribute": "Compact six-axis collaborative arm with white housings, grey joint rings and a "
                                  "two-finger black parallel gripper."},
            {"subject_id": "<|Subject2|>", "display_name": "Red cube",
             "subject_attribute": "Five-centimetre matte red plastic cube."},
            {"subject_id": "<|Subject3|>", "display_name": "Blue cube",
             "subject_attribute": "Five-centimetre matte blue plastic cube."},
        ],
        "init_frame_visual_description":
            "A grey anodized optical breadboard with a grid of threaded holes on a lab bench. The white robot arm "
            "is bolted at the left in a folded home pose, gripper open and pointing down above the bench. A red "
            "cube sits on the breadboard in the middle, and a blue cube sits about twenty centimetres to its right. "
            "Behind them, out of focus, are a monitor and cable trays against a pale wall.",
        "events": [
            {"event_index": 0, "time_range_sec": "0 to 2",
             "event_description": "The arm unfolds and moves its open gripper over the red cube, descends, and "
                                  "closes the fingers on the cube's sides; the cube is lifted a few centimetres off the board.",
             "camera_motion": [{"time_range_sec": "0 to 2", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "0 to 1.2", "action": "<|Subject1|> reaches over the red cube and lowers the open gripper around it."},
                 {"time_range_sec": "1.2 to 2", "action": "<|Subject1|> closes the gripper on <|Subject2|> and lifts it."}]},
            {"event_index": 1, "time_range_sec": "2 to 4",
             "event_description": "Holding the red cube, the arm swings right, positions it above the blue cube, "
                                  "lowers it until it rests squarely on top, and opens the gripper, leaving a "
                                  "two-cube tower.",
             "camera_motion": [{"time_range_sec": "2 to 4", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "2 to 3.3", "action": "<|Subject1|> carries <|Subject2|> over <|Subject3|> and lowers it onto its top face."},
                 {"time_range_sec": "3.3 to 4", "action": "<|Subject1|> opens the gripper and releases the red cube on the blue cube."}]},
            {"event_index": 2, "time_range_sec": "4 to 5",
             "event_description": "The gripper rises clear of the stacked cubes and the arm folds back toward its "
                                  "home pose; the red cube stays balanced on the blue one.",
             "camera_motion": [{"time_range_sec": "4 to 5", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "4 to 5", "action": "<|Subject1|> lifts away and returns to the folded home pose."}]},
        ],
        "quality": Q(),
    },
}


# ---------------------------------------------------------------- I2V A/B: one kitchen still, two action plans
# The same start frame (Ideogram 4.6 in_kitchen) and seed with two different plans, the world-model test PAN2 is
# built for: does the rest of the table stay put while only the planned interaction plays out?
_KITCHEN = {
    "video_style": "Natural-light photographic footage with fine film grain, in one uninterrupted continuous shot.",
    "lighting": "Soft morning daylight from a window at the left, warm patches of sun on the pale wood table, "
                "gentle shadows falling to the right.",
    "perspective_view": "Eye-level view across a light oak table toward a pale grey wall; the camera holds still.",
    "init_frame_visual_description":
        "A light oak table against a plain pale grey wall. At the left a person's bare forearm and right hand, in a "
        "loose white linen sleeve, rest on the table beside a tall clear glass jar two-thirds full of water. In "
        "the centre a small terracotta pot of young basil with three thin stems stands on a pale wooden "
        "chopping board, a few loose basil leaves scattered on the board and table, and a dried brown water "
        "ring on the wood in front of the pot. At the right a white ceramic mug of black coffee with a small "
        "handwritten 'MORNING COFFEE' label gives off a thin wisp of steam. A small pale bowl of coarse salt "
        "sits at the lower left corner and a folded magazine reading 'TODAY'S RECIPE' lies at the lower right.",
}
_HAND = {"subject_id": "<|Subject1|>", "display_name": "Hand",
         "subject_attribute": "A person's right forearm and hand in a loose white linen sleeve, entering from the left edge."}
CAPTIONS["kitchen_water"] = {
    "image": "ideo/int8_mp/in_kitchen",
    "request": "The hand lifts the glass jar and pours a little water into the basil pot, then sets the jar back down.",
    "caption": dict(_KITCHEN, subjects_lifecycle=[
        _HAND,
        {"subject_id": "<|Subject2|>", "display_name": "Water jar",
         "subject_attribute": "Tall clear glass jar two-thirds full of water."},
        {"subject_id": "<|Subject3|>", "display_name": "Basil pot",
         "subject_attribute": "Small terracotta pot of young basil with dark soil."}],
        events=[
            {"event_index": 0, "time_range_sec": "0 to 1.5",
             "event_description": "The hand closes around the glass jar and lifts it a few centimetres off the "
                                  "table, carrying it right toward the basil pot; the water inside sways.",
             "camera_motion": [{"time_range_sec": "0 to 1.5", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "0 to 0.6", "action": "<|Subject1|> wraps its fingers around <|Subject2|>."},
                 {"time_range_sec": "0.6 to 1.5", "action": "<|Subject1|> lifts <|Subject2|> and moves it over the pot."}]},
            {"event_index": 1, "time_range_sec": "1.5 to 3.5",
             "event_description": "The hand tilts the jar and a thin clear stream of water pours onto the dark "
                                  "soil around the basil stems; the soil darkens and glistens, the water level in "
                                  "the jar drops slightly. The coffee mug, magazine and salt bowl stay exactly "
                                  "where they are.",
             "camera_motion": [{"time_range_sec": "1.5 to 3.5", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "1.5 to 3.5", "action": "<|Subject1|> tilts <|Subject2|> and pours water into <|Subject3|>."}]},
            {"event_index": 2, "time_range_sec": "3.5 to 5",
             "event_description": "The hand tips the jar upright, carries it back to the left and sets it down "
                                  "on the table near where it started, then relaxes beside it.",
             "camera_motion": [{"time_range_sec": "3.5 to 5", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "3.5 to 5", "action": "<|Subject1|> returns <|Subject2|> to the table and lets go."}]}],
        quality=Q()),
}
CAPTIONS["kitchen_coffee"] = {
    "image": "ideo/int8_mp/in_kitchen",
    "request": "The hand reaches across the table, picks up the coffee mug by its handle and lifts it out of the top of the frame.",
    "caption": dict(_KITCHEN, subjects_lifecycle=[
        _HAND,
        {"subject_id": "<|Subject2|>", "display_name": "Coffee mug",
         "subject_attribute": "White ceramic mug of steaming black coffee with a small 'MORNING COFFEE' label."}],
        events=[
            {"event_index": 0, "time_range_sec": "0 to 2",
             "event_description": "The hand lifts off the table and the arm reaches right, passing behind the "
                                  "basil pot, until the fingers reach the mug's handle. The glass jar stays where "
                                  "it is at the left.",
             "camera_motion": [{"time_range_sec": "0 to 2", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "0 to 2", "action": "<|Subject1|> reaches across the table to <|Subject2|>."}]},
            {"event_index": 1, "time_range_sec": "2 to 3.2",
             "event_description": "The fingers hook through the handle and the hand lifts the mug a little above "
                                  "the table; the coffee surface tilts slightly and the wisp of steam trails.",
             "camera_motion": [{"time_range_sec": "2 to 3.2", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "2 to 3.2", "action": "<|Subject1|> grips the handle of <|Subject2|> and lifts it."}]},
            {"event_index": 2, "time_range_sec": "3.2 to 5",
             "event_description": "The hand raises the mug upward and out through the top of the frame, the arm "
                                  "following it; the table is left with the jar, the basil pot, the salt bowl, the "
                                  "magazine and a faint ring where the mug stood.",
             "camera_motion": [{"time_range_sec": "3.2 to 5", "camera_motion": ["static"]}],
             "contained_actions": [
                 {"time_range_sec": "3.2 to 5", "action": "<|Subject1|> carries <|Subject2|> up and out of frame."},
                 {"time_range_sec": "4 to 5", "action": "<|Subject1|> leaves the frame."}]}],
        quality=Q()),
}

_ORDER = ("video_style", "lighting", "perspective_view", "subjects_lifecycle", "init_frame_visual_description", "events", "quality")
for _k in ("kitchen_water", "kitchen_coffee"):
    CAPTIONS[_k]["caption"] = {k: CAPTIONS[_k]["caption"][k] for k in _ORDER}
