#!/usr/bin/env python3
"""Render the profile-picture collection (ideas.py x styles.py) with every text-to-image model here.

    python3 render.py --list                 # counts per model and collection
    python3 render.py --pilot 4              # 4 pictures per model into <output>/pfp_pilot
    python3 render.py [--lanes 0,1]          # everything; resumes
    python3 render.py --redo ids.txt         # new seeds for the picture ids listed (one per line), by another model

Each subject is rendered VARIANTS times: another style, backdrop and model each time. The plan is
deterministic. Both lanes pull whole models from one queue, so each model is loaded once; the ones with
large text encoders stay on the first lane, so the host never loads two of them at a time.
Results: <output>/newmodels/pfp/results.jsonl, one line per picture (the last line for an id wins).
"""
import argparse
import collections
import json
import os
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from comfy_client import Comfy  # noqa: E402
from graph import G, L, finalize  # noqa: E402
from jobs import load  # noqa: E402
from lanes import RESULTS, repo_rel  # noqa: E402
from ideas import COLLECTIONS  # noqa: E402
from styles import BACKDROPS, STYLES  # noqa: E402

VARIANTS = 4
SIDE = 1024
OUT = os.path.join(RESULTS, "pfp")
cmpm, ph3, h3, ideo, ming = (load("p-h3-image", "compare_models"), load("p-h3-image"), load("minimax-h3-image"),
                             load("ideogram-4.6"), load("ming-image"))


def qwen21(prompt, seed, prefix):
    """image_qwen_image_2_1_t2i, prompt enhancer off: 25 steps euler/simple, cfg 1."""
    g = G()
    m = g.add("QwenImage21Cache", model=L(g.add("UNETLoader", unet_name="qwen_image_2.1_int8_convrot.safetensors")))
    clip = g.add("CLIPLoader", clip_name="qwen3vl_8b_int8_convrot.safetensors", type="qwen_image")
    vae = g.add("VAELoader", vae_name="qwen_image_2.1_vae_bf16.safetensors")
    c = g.add("TextEncodeQwenImage21", clip=L(clip), prompt=prompt, negative_prompt="")
    s = g.add("KSampler", model=L(m), positive=L(c), negative=L(c, 1), seed=seed, steps=25, cfg=1.0, sampler_name="euler",
              scheduler="simple", denoise=1.0, latent_image=L(g.add("EmptyLatentImage", width=SIDE, height=SIDE, batch_size=1)))
    g.add("SaveImage", images=L(g.add("VAEDecode", samples=L(s), vae=L(vae))), filename_prefix=prefix)
    return finalize(g)


def qwen2512(prompt, seed, prefix):
    """image_qwen_Image_2512 with its Lightning LoRA switch on: 4 steps, cfg 1."""
    g = G()
    u = g.add("UNETLoader", unet_name="qwen_image_2512_fp8_e4m3fn.safetensors")
    u = g.add("LoraLoaderModelOnly", model=L(u), lora_name="Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors",
              strength_model=1.0)
    m = g.add("ModelSamplingAuraFlow", model=L(u), shift=3.1)
    clip = g.add("CLIPLoader", clip_name="qwen_2.5_vl_7b_fp8_scaled.safetensors", type="qwen_image")
    vae = g.add("VAELoader", vae_name="qwen_image_vae.safetensors")
    c = g.add("CLIPTextEncode", clip=L(clip), text=prompt)
    s = g.add("KSampler", model=L(m), positive=L(c), negative=L(g.add("ConditioningZeroOut", conditioning=L(c))), seed=seed,
              steps=4, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0,
              latent_image=L(g.add("EmptySD3LatentImage", width=SIDE, height=SIDE, batch_size=1)))
    g.add("SaveImage", images=L(g.add("VAEDecode", samples=L(s), vae=L(vae))), filename_prefix=prefix)
    return finalize(g)


def klein2(prompt, seed, prefix):
    """image_flux2_klein_text_to_image, the distilled 4B graph: 4 steps, cfg 1."""
    g = G()
    u = g.add("UNETLoader", unet_name="flux-2-klein-4b-fp8.safetensors")
    clip = g.add("CLIPLoader", clip_name="qwen_3_4b.safetensors", type="flux2")
    vae = g.add("VAELoader", vae_name="flux2-vae.safetensors")
    c = g.add("CLIPTextEncode", clip=L(clip), text=prompt)
    gd = g.add("CFGGuider", model=L(u), positive=L(c), negative=L(g.add("ConditioningZeroOut", conditioning=L(c))), cfg=1.0)
    s = g.add("SamplerCustomAdvanced", noise=L(g.add("RandomNoise", noise_seed=seed)), guider=L(gd),
              sampler=L(g.add("KSamplerSelect", sampler_name="euler")),
              sigmas=L(g.add("Flux2Scheduler", steps=4, width=SIDE, height=SIDE)),
              latent_image=L(g.add("EmptyFlux2LatentImage", width=SIDE, height=SIDE, batch_size=1)))
    g.add("SaveImage", images=L(g.add("VAEDecode", samples=L(s), vae=L(vae))), filename_prefix=prefix)
    return finalize(g)


# key -> (label, share of the collection, needs the first lane, build(prompt, seed, prefix))
MODELS = {
    "h3img": ("MiniMax-H3-Image", 1.0, True, lambda p, s, f: h3.build(p, s, SIDE, SIDE, filename_prefix=f)),
    "ph3": ("P-H3-Image", 1.0, True, lambda p, s, f: ph3.build(p, s, SIDE, SIDE, filename_prefix=f)),
    "ming02": ("Ming-Image 0.2", 0.7, True, lambda p, s, f: ming.ming_t2i(p, "0.2", SIDE, SIDE, s, prefix=f)),
    "ming01": ("Ming-Image 0.1", 0.5, True, lambda p, s, f: ming.ming_t2i(p, "0.1", SIDE, SIDE, s, prefix=f)),
    "ideogram_magic": ("Ideogram 4.6 + Magic Prompt", 0.4, False,
                       lambda p, s, f: ideo.ideogram(p, SIDE, SIDE, seed=s, mp_seed=s % 2**31, prefix=f)),
    "ideogram": ("Ideogram 4.6", 1.0, False, lambda p, s, f: ideo.ideogram(p, SIDE, SIDE, magic=False, seed=s, prefix=f)),
    "klein3": ("FLUX.3 Klein", 1.0, False, lambda p, s, f: cmpm.build("klein", p, s, SIDE, SIDE, f)),
    "krea2": ("Krea-2 Turbo", 1.0, False, lambda p, s, f: cmpm.build("krea2", p, s, SIDE, SIDE, f)),
    "qwen21": ("Qwen-Image 2.1", 1.0, False, qwen21),
    "qwen2512": ("Qwen-Image 2512 Lightning", 1.0, False, qwen2512),
    "zimage": ("Z-Image Turbo", 1.0, False, lambda p, s, f: cmpm.build("zimage", p, s, SIDE, SIDE, f)),
    "klein2": ("FLUX.2 Klein 4B", 1.0, False, klein2),
}


RETRY = ("qwen21", "h3img", "ideogram", "krea2", "qwen2512")


def article(s):
    return s[0].upper() + s[1:]


def prompt_for(subject, style, backdrop):
    _, family, text = STYLES[style]
    return ("%s. %s, as the single subject, centred and filling most of the square frame, close-up with a clear expression "
            "and a bold silhouette that still reads at thumbnail size. Background: %s, simple and uncluttered."
            % (article(text), article(subject), backdrop))


def plan():
    """[{id, collection, subject, style, backdrop, model, seed, prompt, vibes}], deterministic."""
    rng = random.Random(20261218)
    pics = []
    for cid, label, vibes, styles, subjects in COLLECTIONS:
        for i, subj in enumerate(subjects):
            for v in range(VARIANTS):
                # every subject gets VARIANTS different styles; the offset cycles them all through the block
                style = styles[(i * VARIANTS + v + (i * VARIANTS) // len(styles)) % len(styles)] if len(styles) > VARIANTS \
                    else styles[v % len(styles)]
                pics.append({"id": "%s_%02d%s" % (cid, i + 1, "abcd"[v]), "collection": cid, "subject": subj, "style": style,
                             "vibes": vibes, "backdrop": rng.choice(BACKDROPS[STYLES[style][1]]), "seed": rng.randrange(2**48)})
    # models: deal shares evenly, never the same model twice for one subject
    total = sum(m[1] for m in MODELS.values())
    left = {k: m[1] / total * len(pics) for k, m in MODELS.items()}
    for i in range(0, len(pics), VARIANTS):
        ks = sorted(left, key=lambda k: -(left[k] / MODELS[k][1] + rng.random() * 12))[:VARIANTS]
        rng.shuffle(ks)
        for p, k in zip(pics[i:i + VARIANTS], ks):
            p["model"] = k
            left[k] -= 1
    for p in pics:
        p["prompt"] = prompt_for(p["subject"], p["style"], p["backdrop"])
    return pics


def read_results(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def mem_available_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576


def run_model(c, key, pics, sink, prefix, depth=3):
    """Keep `depth` prompts queued so the GPU never waits for the client."""
    todo, live, n, t0 = collections.deque(pics), {}, 0, time.time()
    while todo or live:
        while todo and len(live) < depth:
            p = todo.popleft()
            wf = MODELS[key][3](p["prompt"], p["seed"], "%s/%s/%s" % (prefix, key, p["id"]))
            live[c._post("/prompt", {"prompt": wf, "client_id": c.client_id})["prompt_id"]] = p
        time.sleep(0.25)
        for pid in list(live):
            h = c._get("/history/" + pid).get(pid)
            if not h:
                continue
            p = live.pop(pid)
            ms = {m[0]: m[1] for m in h["status"]["messages"]}
            r = {k: p[k] for k in ("id", "model", "style", "seed", "prompt")}
            r["status"] = h["status"]["status_str"]
            if r["status"] == "success":
                f = next(f for o in h["outputs"].values() for f in o.get("images", []) if f["type"] == "output")
                r["out"] = repo_rel(os.path.join(c.host_out, f["subfolder"], f["filename"]))
                r["exec_s"] = (ms["execution_success"]["timestamp"] - ms["execution_start"]["timestamp"]) / 1000.0
            else:
                r["error"] = str((ms.get("execution_error") or {}).get("exception_message"))[:500]
                print("FAIL", p["id"], key, r["error"], flush=True)
            sink(r)
            n += 1
    print("%s %-15s lane %s: %4d pictures in %5.0f s, %.2f s each; host RAM free %.0f GiB"
          % (time.strftime("%H:%M:%S"), key, c.url[-4:], n, time.time() - t0, (time.time() - t0) / max(n, 1),
             mem_available_gib()), flush=True)


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--lanes", default="0,1")
    a.add_argument("--pilot", type=int, help="N pictures per model, kept apart from the collection")
    a.add_argument("--redo", help="file of picture ids to render again with new seeds")
    a.add_argument("--add", default="", metavar="TEXT", help="with --redo: a sentence to add to the prompts")
    a.add_argument("--list", action="store_true")
    a = a.parse_args()
    pics = plan()
    if a.list:
        print(len(pics), "pictures")
        for f in ("model", "style"):
            print(collections.Counter(p[f] for p in pics).most_common())
        return
    name = "pfp_pilot" if a.pilot else "pfp"
    path = os.path.join(OUT, "pilot.jsonl" if a.pilot else "results.jsonl")
    os.makedirs(OUT, exist_ok=True)
    done = read_results(path)
    if a.redo:
        ids = set(open(a.redo).read().split())
        used, n = collections.defaultdict(list), 0
        for p in pics:
            used[p["id"][:-1]].append(done.get(p["id"], p)["model"])
        redo = []
        for p in pics:
            if p["id"] in ids:  # a model that follows prompts closely, and that no sibling used if possible
                ks = [RETRY[(n + i) % len(RETRY)] for i in range(len(RETRY))]
                k = next((k for k in ks if k not in used[p["id"][:-1]]), ks[0])
                used[p["id"][:-1]].append(k)
                redo.append(dict(p, prompt=(p["prompt"] + " " + a.add).strip(), model=k, seed=(done.get(p["id"], p)["seed"] * 31 + 7) % 2**48))
                n += 1
        pics = redo
    else:
        pics = [p for p in pics if done.get(p["id"], {}).get("status") != "success"]
    by = collections.defaultdict(list)
    for p in pics:
        by[p["model"]].append(p)
    if a.pilot:
        by = {k: v[::max(1, len(v) // a.pilot)][:a.pilot] for k, v in by.items()}
    queue, lock, f = [k for k in MODELS if by.get(k)], threading.Lock(), open(path, "a")

    def sink(r):
        with lock:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()

    def worker(lane_no, first):
        c = Comfy(lane_no=lane_no)
        while True:
            with lock:
                k = next((k for k in (queue if first else reversed(queue)) if first or not MODELS[k][2]), None)
                if k is None:
                    return
                queue.remove(k)
            c.free()
            try:
                run_model(c, k, by[k], sink, name)
            except Exception as e:  # a rejected graph or a server error: report it, go on with the next model
                print("ERROR", k, repr(e)[:1500], flush=True)

    ts = [threading.Thread(target=worker, args=(int(n), i == 0)) for i, n in enumerate(a.lanes.split(","))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for n in a.lanes.split(","):
        Comfy(lane_no=int(n)).free()


if __name__ == "__main__":
    main()
