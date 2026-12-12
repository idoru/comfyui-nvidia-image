#!/usr/bin/env python3
"""Build API-format ComfyUI prompts for the six LTX-2.5 IC-LoRA workflows.

This is the IC-LoRA extension of workflows/ltx-2.5/build_workflow.py. Where that
file hand-flattens two ~20-node graphs, these six are 30-60 nodes across 6-10
nested subgraphs, so they are flattened mechanically by ../lib/flatten.py and then
patched here.

What the patching does, and why:

  * disable the prompt enhancer. The templates ship `TextGenerateLTX2Prompt`
    (gemma4-e2b) wired in front of `CLIPTextEncode`. workflows/ltx-2.5 defaults it
    OFF for reproducibility and host RAM, and host RAM is the binding constraint
    on this box. `--enhance` puts it back.

  * never use GemmaAPITextEncode. Those are remote LTX-cloud nodes and no key is
    configured. flatten.py's constant folding already resolves the API/local
    switch to the local branch and prunes the API nodes out of the graph entirely.

  * remove bypassed image-conditioning nodes rather than leaving them wired.
    `LTXVImgToVideoInplace(bypass=True)` returns its latent untouched, but `image`
    is still a REQUIRED input, so ComfyUI would still validate and execute the
    upstream `LoadImage` -- which in these templates holds "" and fails combo
    validation. Bypassed nodes must be spliced out, not just flagged.

  * pin every runtime input: prompt, seeds, input filenames, frame counts.

Frame-count grid: LTX-2.5 needs `length % 8 == 1`, cap 1000. For the four
video-driven workflows the length is NOT set here -- it is read off the source
video at runtime (GetImageSize.batch_size), so the *asset* must already be on the
grid. See assets/SOURCES.md.
"""
import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib"))
import flatten  # noqa: E402

TPL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tpl")

TEMPLATES = {
    "motion_track":  "LTX-2.5_ICLoRA_Motion_Track_Distilled.json",
    "union_control": "LTX-2.5_ICLoRA_Union_Control_Distilled.json",
    "ingredients":   "LTX-2.5_ICLoRA_Ingredients_Single_Stage_Distilled.json",
    "inpaint":       "LTX-2.5_ICLoRA_Inpaint_Two_Stage_Distilled.json",
    "outpaint":      "LTX-2.5_ICLoRA_Outpaint_Two_Stage_Distilled.json",
    "v2v_shave":     "LTX-2.5_V2V_ICLoRA_Single_Stage_Distilled.json",
}

SIGMAS_STAGE1 = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"


# --------------------------------------------------------------------------- helpers

def find(g, class_type, **match):
    """All node ids of `class_type` whose inputs match the given literals."""
    out = []
    for nid, n in g.items():
        if n["class_type"] != class_type:
            continue
        if all(n["inputs"].get(k) == v for k, v in match.items()):
            out.append(nid)
    return sorted(out, key=int)


def one(g, class_type, **match):
    r = find(g, class_type, **match)
    if len(r) != 1:
        raise SystemExit("expected exactly one %s%s, found %s"
                         % (class_type, match or "", r))
    return r[0]


def consumers(g, nid, slot=None):
    """[(consumer_id, input_name)] reading an output of `nid`."""
    out = []
    for cid, n in g.items():
        for name, v in n["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and v[0] == nid:
                if slot is None or v[1] == slot:
                    out.append((cid, name))
    return out


def splice_out(g, nid, passthrough="latent", out_slot=0):
    """Remove `nid`, rewiring everything that read its output to `nid.passthrough`.

    Used for image-conditioning nodes whose `bypass` is on: the node is a no-op at
    runtime but its required `image` input would still drag a dead LoadImage into
    execution.
    """
    src = g[nid]["inputs"][passthrough]
    for cid, name in consumers(g, nid, out_slot):
        g[cid]["inputs"][name] = src
    del g[nid]


def prune(g, roots=None):
    """Drop everything not reachable from the output nodes."""
    roots = roots or [nid for nid, n in g.items()
                      if n["class_type"] in flatten.OUTPUT_TYPES]
    keep, stack = set(), list(roots)
    while stack:
        nid = stack.pop()
        if nid in keep or nid not in g:
            continue
        keep.add(nid)
        for v in g[nid]["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                stack.append(v[0])
    for nid in [n for n in g if n not in keep]:
        del g[nid]
    return g


def text_encoders(g):
    """(positive_id, negative_id) CLIPTextEncode, found via LTXVConditioning.

    The templates contain several LTXVConditioning nodes chained together; the one
    that actually reads CLIPTextEncode directly is the head of the chain.
    """
    for nid, n in g.items():
        if n["class_type"] != "LTXVConditioning":
            continue
        p, q = n["inputs"].get("positive"), n["inputs"].get("negative")
        if (isinstance(p, list) and g.get(p[0], {}).get("class_type") == "CLIPTextEncode"
                and isinstance(q, list)
                and g.get(q[0], {}).get("class_type") == "CLIPTextEncode"):
            return p[0], q[0]
    raise SystemExit("could not locate the positive/negative CLIPTextEncode pair")


def set_prompts(g, positive, negative, enhance=False, enhancer_seed=457289196):
    """Wire the prompt in, and by default remove the gemma4-e2b enhancer."""
    pos, neg = text_encoders(g)
    g[neg]["inputs"]["text"] = negative
    src = g[pos]["inputs"].get("text")
    enh = src[0] if (isinstance(src, list)
                     and g.get(src[0], {}).get("class_type")
                     == "TextGenerateLTX2Prompt") else None
    if enhance:
        if enh is None:
            raise SystemExit("this template has no TextGenerateLTX2Prompt to enable")
        g[enh]["inputs"]["prompt"] = positive
        g[enh]["inputs"]["sampling_mode.seed"] = enhancer_seed
    else:
        g[pos]["inputs"]["text"] = positive     # enhancer becomes unreachable
    return pos, neg


def _depends_on(g, nid, target, _seen=None):
    _seen = _seen if _seen is not None else set()
    if nid in _seen:
        return False
    _seen.add(nid)
    for v in g.get(nid, {}).get("inputs", {}).values():
        if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
            if v[0] == target or _depends_on(g, v[0], target, _seen):
                return True
    return False


def set_seeds(g, seed, seed2=None):
    """Assign noise seeds STAGE 1 FIRST, in true dependency order.

    Node id order is not stage order: in the Inpaint and Outpaint templates the
    stage-2 sampler has the LOWER id, so assigning by id would put --seed on the
    refinement pass and leave stage 1 -- the pass that decides the composition --
    on seed+1. Order the samplers by whether one feeds the other instead.
    """
    found = find(g, "SamplerCustomAdvanced")
    # NB: key must close over a separate list -- list.sort() empties the list it is
    # sorting for the duration of the call, so a key reading `samplers` sees [].
    depth = {s: sum(1 for o in found if o != s and _depends_on(g, s, o))
             for s in found}
    samplers = sorted(found, key=lambda s: (depth[s], int(s)))
    seeds = [seed, seed2 if seed2 is not None else seed + 1]
    out = []
    for i, s in enumerate(samplers):
        noise = g[s]["inputs"].get("noise")
        if isinstance(noise, list) and g.get(noise[0], {}).get("class_type") == "RandomNoise":
            g[noise[0]]["inputs"]["noise_seed"] = seeds[min(i, len(seeds) - 1)]
            out.append(noise[0])
    return out


def set_lora(g, strength=None, name=None):
    nid = one(g, "LTXICLoRALoaderModelOnly")
    if strength is not None:
        g[nid]["inputs"]["strength_model"] = strength
    if name is not None:
        g[nid]["inputs"]["lora_name"] = name
    return nid


def set_guide(g, strength=None, frame_idx=None):
    """IC-LoRA guide injection strength (LTXAddVideoICLoRAGuide[Advanced])."""
    ids = find(g, "LTXAddVideoICLoRAGuide") + find(g, "LTXAddVideoICLoRAGuideAdvanced")
    for nid in ids:
        if strength is not None:
            g[nid]["inputs"]["strength"] = strength
        if frame_idx is not None:
            g[nid]["inputs"]["frame_idx"] = frame_idx
    return ids


def set_cfg(g, cfg):
    for nid in find(g, "CFGGuider"):
        g[nid]["inputs"]["cfg"] = cfg


def set_prefix(g, prefix):
    for nid in find(g, "SaveVideo"):
        if g[nid]["inputs"].get("filename_prefix") == "tracks":
            g[nid]["inputs"]["filename_prefix"] = prefix + "_tracks"
        else:
            g[nid]["inputs"]["filename_prefix"] = prefix


def drop_start_image(g):
    """Splice out every image-conditioning node fed by a LoadImage.

    Returns the number removed. These templates default `bypass` inconsistently
    (Inpaint/Outpaint ship it True, Union/V2V ship it False) but in every case the
    LoadImage behind it is empty, so the chain has to go unless a still is given.
    """
    n = 0
    for ct in ("LTXVImgToVideoInplace", "LTXVImgToVideoConditionOnly"):
        for nid in find(g, ct):
            splice_out(g, nid, "latent")
            n += 1
    return n


def base(name):
    wf = json.load(open(os.path.join(TPL, TEMPLATES[name])))
    g, _, notes = flatten.flatten(wf)
    return g, notes


# --------------------------------------------------------------------------- builders

def build_v2v_shave(a):
    """V2V Instant-Shave: source video -> guide frames -> shaved subject.

    Single stage. Size, length, fps and audio all come from the source video.
    """
    g, notes = base("v2v_shave")
    set_prompts(g, a.prompt, a.negative, a.enhance, a.enhancer_seed)
    set_seeds(g, a.seed)
    set_lora(g, a.lora_strength)
    set_guide(g, a.guide_strength)
    set_cfg(g, a.cfg)
    g[one(g, "LoadVideo")]["inputs"]["file"] = a.video
    if a.image:
        nid = one(g, "LTXVImgToVideoInplace")
        g[nid]["inputs"]["bypass"] = False
        g[nid]["inputs"]["strength"] = a.img_strength
        g[one(g, "LoadImage")]["inputs"]["image"] = a.image
    else:
        drop_start_image(g)
    if a.short_side:
        g[one(g, "ResizeImageMaskNode",
              **{"resize_type": "scale shorter dimension"})
          ]["inputs"]["resize_type.shorter_size"] = a.short_side
    set_prefix(g, a.prefix)
    return prune(g), notes


def build_union_control(a):
    """Union Control: reference video -> annotator -> structural control.

    Two stages (8 steps + x2 latent upscale + 3 steps). The annotator is swappable:
    the template wires Depth and leaves Canny/Pose disconnected, so switching means
    rewiring, not toggling a widget.
    """
    g, notes = base("union_control")
    set_prompts(g, a.prompt, a.negative, a.enhance, a.enhancer_seed)
    set_seeds(g, a.seed, a.seed2)
    set_lora(g, a.lora_strength)
    set_guide(g, a.guide_strength)
    set_cfg(g, a.cfg)
    g[one(g, "LoadVideo")]["inputs"]["file"] = a.video

    # the Resize that feeds LTXAddVideoICLoRAGuide is where the annotator plugs in
    sink = one(g, "ResizeImageMaskNode", **{"resize_type": "scale to multiple"})
    frames = one(g, "ResizeImageMaskNode",
                 **{"resize_type": "scale shorter dimension"})
    if a.short_side:
        g[frames]["inputs"]["resize_type.shorter_size"] = a.short_side

    if a.control == "depth":
        g[one(g, "VideoDepthAnythingProcess")]["inputs"]["input_size"] = a.depth_input_size
        g[one(g, "VideoDepthAnythingProcess")]["inputs"]["max_res"] = a.depth_max_res
        g[one(g, "LoadVideoDepthAnythingModel")]["inputs"]["model"] = a.depth_model
    elif a.control == "pose":
        # DWPreprocessor is present in the template but disconnected; re-create it
        # rather than resurrect it, so its settings are explicit here.
        nid = str(max(int(k) for k in g) + 1)
        g[nid] = {"class_type": "DWPreprocessor",
                  "inputs": {"image": [frames, 0], "detect_hand": "enable",
                             "detect_body": "enable", "detect_face": "enable",
                             "resolution": a.pose_resolution,
                             "bbox_detector": "yolox_l.onnx",
                             "pose_estimator": "dw-ll_ucoco_384_bs5.torchscript.pt",
                             "scale_stick_for_xinsr_cn": "disable"}}
        g[sink]["inputs"]["input"] = [nid, 0]
    elif a.control == "canny":
        nid = str(max(int(k) for k in g) + 1)
        g[nid] = {"class_type": "CannyEdgePreprocessor",
                  "inputs": {"image": [frames, 0], "low_threshold": a.canny_low,
                             "high_threshold": a.canny_high,
                             "resolution": a.pose_resolution}}
        g[sink]["inputs"]["input"] = [nid, 0]
    else:
        raise SystemExit("--control must be depth|pose|canny")

    if a.image:
        for nid in find(g, "LTXVImgToVideoInplace"):
            g[nid]["inputs"]["bypass"] = False
        g[one(g, "LoadImage")]["inputs"]["image"] = a.image
    else:
        drop_start_image(g)
    if a.single_stage:
        _drop_stage2(g)
    set_prefix(g, a.prefix)
    return prune(g), notes


def build_motion_track(a):
    """Motion Track: one still + hand-drawn sparse tracks -> directed motion.

    `points_store` is a JSON list of splines, each a list of {x,y} control points in
    the pixel space of the RESIZED still (shorter side --short-side, rounded up to a
    multiple of 32*latent_downscale_factor). `points_to_sample` must equal the frame
    count so every frame gets a position.
    """
    g, notes = base("motion_track")
    set_prompts(g, a.prompt, a.negative, a.enhance, a.enhancer_seed)
    set_seeds(g, a.seed)
    set_lora(g, a.lora_strength)
    set_guide(g, a.guide_strength)
    set_cfg(g, a.cfg)
    g[one(g, "LoadImage")]["inputs"]["image"] = a.image
    ed = one(g, "LTXVSparseTrackEditor")
    if a.tracks:
        pts = (open(a.tracks).read() if os.path.exists(a.tracks) else a.tracks).strip()
        json.loads(pts)   # fail loudly here rather than at runtime
        g[ed]["inputs"]["points_store"] = pts
        g[ed]["inputs"]["coordinates"] = "[]"
    g[ed]["inputs"]["points_to_sample"] = a.length
    g[one(g, "EmptyLTXVLatentVideo")]["inputs"]["length"] = a.length
    la = one(g, "LTXVEmptyLatentAudio")
    g[la]["inputs"]["frames_number"] = a.length
    g[la]["inputs"]["frame_rate"] = int(a.fps)
    for nid in find(g, "LTXVConditioning"):
        g[nid]["inputs"]["frame_rate"] = a.fps
    for nid in find(g, "CreateVideo"):
        g[nid]["inputs"]["fps"] = a.fps
    if a.short_side:
        g[one(g, "ResizeImageMaskNode",
              **{"resize_type": "scale shorter dimension"})
          ]["inputs"]["resize_type.shorter_size"] = a.short_side
    nid = one(g, "LTXVImgToVideoInplace")
    g[nid]["inputs"]["strength"] = a.img_strength
    set_prefix(g, a.prefix)
    return prune(g), notes


def build_ingredients(a):
    """Ingredients: one reference sheet held on every frame as the IC-LoRA guide.

    The sheet is a single image containing the characters/props/wardrobe/location
    laid out side by side. It is NOT the first frame -- it steers the whole clip.
    """
    g, notes = base("ingredients")
    set_prompts(g, a.prompt, a.negative, a.enhance, a.enhancer_seed)
    set_seeds(g, a.seed)
    set_lora(g, a.lora_strength)
    set_guide(g, a.guide_strength)
    set_cfg(g, a.cfg)
    g[one(g, "LoadImage")]["inputs"]["image"] = a.image
    g[one(g, "EmptyLTXVLatentVideo")]["inputs"]["length"] = a.length
    g[one(g, "RepeatImageBatch")]["inputs"]["amount"] = a.length
    la = one(g, "LTXVEmptyLatentAudio")
    g[la]["inputs"]["frames_number"] = a.length
    g[la]["inputs"]["frame_rate"] = int(a.fps)
    for nid in find(g, "LTXVConditioning"):
        g[nid]["inputs"]["frame_rate"] = a.fps
    for nid in find(g, "CreateVideo"):
        g[nid]["inputs"]["fps"] = a.fps
    if a.short_side:
        g[one(g, "ResizeImageMaskNode",
              **{"resize_type": "scale shorter dimension"})
          ]["inputs"]["resize_type.shorter_size"] = a.short_side
    if a.sampler:
        for nid in find(g, "KSamplerSelect"):
            g[nid]["inputs"]["sampler_name"] = a.sampler
    set_prefix(g, a.prefix)
    return prune(g), notes


def _drop_stage2(g):
    """Collapse a two-stage graph to stage 1 only (cheap preview)."""
    # stage 2 is the branch behind the SaveVideo; stage 1 ends at the first
    # LTXVCropGuides. Rewire the final decode to stage 1's latents.
    raise SystemExit("--single-stage is not implemented for this template; the "
                     "stage-2 blend is what composites the result back onto the "
                     "source, so removing it changes what the workflow means")


def _prep_masked(a, g):
    """Shared Inpaint/Outpaint wiring."""
    set_prompts(g, a.prompt, a.negative, a.enhance, a.enhancer_seed)
    set_seeds(g, a.seed, a.seed2)
    set_lora(g, a.lora_strength)
    set_guide(g, a.guide_strength)
    set_cfg(g, a.cfg)
    if a.short_side:
        for nid in find(g, "ResizeImageMaskNode",
                        **{"resize_type": "scale shorter dimension"}):
            g[nid]["inputs"]["resize_type.shorter_size"] = a.short_side
    if a.no_audio_ref:
        # frozen source audio -> let the model generate audio instead
        for nid in find(g, "LTXVSetAudioRefTokens"):
            splice_out(g, nid, "audio_latent", out_slot=2)
    set_prefix(g, a.prefix)


def build_inpaint(a):
    """Inpaint: source video + B&W mask video -> regenerated masked region.

    Two stages, each followed by a Laplacian-pyramid blend back onto the source, so
    only the masked region changes. White = inpaint, black = keep.
    """
    g, notes = base("inpaint")
    _prep_masked(a, g)
    lv = find(g, "LoadVideo")
    # the source video is the one whose audio is used; the mask goes through ImageToMask
    mask_gvc = g[one(g, "ImageToMask")]["inputs"]["image"][0]
    mask_lv = g[mask_gvc]["inputs"]["video"][0]
    src_lv = [n for n in lv if n != mask_lv]
    if len(src_lv) != 1:
        raise SystemExit("could not disambiguate source vs mask LoadVideo: %s" % lv)
    g[src_lv[0]]["inputs"]["file"] = a.video
    g[mask_lv]["inputs"]["file"] = a.mask
    for nid, r in zip(find(g, "LTXVDilateVideoMask"), (a.mask_dilate1, a.mask_dilate2)):
        if r is not None:
            g[nid]["inputs"]["spatial_radius"] = r
    if a.image:
        for nid in find(g, "LTXVImgToVideoInplace"):
            g[nid]["inputs"]["bypass"] = False
        g[one(g, "LoadImage")]["inputs"]["image"] = a.image
    else:
        drop_start_image(g)
    return prune(g), notes


def build_outpaint(a):
    """Outpaint: source video -> canvas extended to --target-width x --target-height.

    The mask is generated by ImagePadForOutpaintTargetSize; no mask input needed.
    """
    g, notes = base("outpaint")
    _prep_masked(a, g)
    g[one(g, "LoadVideo")]["inputs"]["file"] = a.video
    pad = one(g, "ImagePadForOutpaintTargetSize")
    g[pad]["inputs"]["target_width"] = a.target_width
    g[pad]["inputs"]["target_height"] = a.target_height
    g[pad]["inputs"]["feathering"] = a.feathering
    if a.image:
        for nid in find(g, "LTXVImgToVideoConditionOnly"):
            g[nid]["inputs"]["bypass"] = False
        g[one(g, "LoadImage")]["inputs"]["image"] = a.image
    else:
        drop_start_image(g)
    return prune(g), notes


BUILDERS = {
    "motion_track": build_motion_track,
    "union_control": build_union_control,
    "ingredients": build_ingredients,
    "inpaint": build_inpaint,
    "outpaint": build_outpaint,
    "v2v_shave": build_v2v_shave,
}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("workflow", choices=sorted(BUILDERS))
    p.add_argument("--prompt", default="")
    p.add_argument("--negative", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seed2", type=int, default=None, help="stage-2 seed (default seed+1)")
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--sampler", default=None)
    p.add_argument("--video", default="", help="filename inside ComfyUI/input")
    p.add_argument("--mask", default="", help="mask video filename (inpaint)")
    p.add_argument("--image", default="", help="still filename inside ComfyUI/input")
    p.add_argument("--tracks", default=None, help="points_store JSON, or a path to it")
    p.add_argument("--length", type=int, default=121, help="frames; must be 1+8k")
    p.add_argument("--fps", type=float, default=24.0)
    p.add_argument("--short-side", type=int, default=None,
                   help="generation short side (template: 544 single-stage, 1024 two-stage)")
    p.add_argument("--lora-strength", type=float, default=None)
    p.add_argument("--guide-strength", type=float, default=None,
                   help="LTXAddVideoICLoRAGuide strength")
    p.add_argument("--img-strength", type=float, default=0.7)
    p.add_argument("--control", default="depth", choices=("depth", "pose", "canny"))
    p.add_argument("--depth-model", default="video_depth_anything_vits.pth")
    p.add_argument("--depth-input-size", type=int, default=518)
    p.add_argument("--depth-max-res", type=int, default=960)
    p.add_argument("--pose-resolution", type=int, default=512)
    p.add_argument("--canny-low", type=int, default=100)
    p.add_argument("--canny-high", type=int, default=200)
    p.add_argument("--target-width", type=int, default=1920)
    p.add_argument("--target-height", type=int, default=1088)
    p.add_argument("--feathering", type=int, default=0)
    p.add_argument("--mask-dilate1", type=int, default=None)
    p.add_argument("--mask-dilate2", type=int, default=None)
    p.add_argument("--no-audio-ref", action="store_true",
                   help="stop freezing the source audio; generate audio instead")
    p.add_argument("--single-stage", action="store_true")
    p.add_argument("--enhance", action="store_true", help="gemma4-e2b prompt rewriter")
    p.add_argument("--enhancer-seed", type=int, default=457289196)
    p.add_argument("--prefix", default=None)
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()

    if a.prefix is None:
        a.prefix = "video/LTX25_%s" % a.workflow
    if a.length % 8 != 1:
        sys.exit("--length %d is not on the 1+8k grid (nearest: %d)"
                 % (a.length, 1 + ((a.length - 1) // 8) * 8))
    if a.length > 1000:
        sys.exit("--length %d exceeds the 1000-frame cap" % a.length)

    flatten.WIDGET_MISMATCH.clear()
    g, notes = BUILDERS[a.workflow](a)
    for n in notes:
        sys.stderr.write("note: %s\n" % n)
    js = json.dumps(g, indent=2)
    if a.out == "-":
        print(js)
    else:
        open(a.out, "w").write(js + "\n")
        sys.stderr.write("%s: %d nodes -> %s\n" % (a.workflow, len(g), a.out))


if __name__ == "__main__":
    main()
