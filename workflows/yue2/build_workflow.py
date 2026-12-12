#!/usr/bin/env python3
"""API-format YuE2 text-to-music (ComfyUI 0.45.0 native nodes).

Mirrors the official audio_yue2_text2music template: YuE2 3B int8_convrot
checkpoint -> YuE2GenerateMusic (autoregressive semantic tokens; the optional
ABC melody/chord plan is off by default, as in the template) -> an empty latent
of the returned length -> KSampler 32 steps dpm_2 / sgm_uniform, cfg 1, zeroed
negative -> VAEDecodeAudio -> FLAC.

    python3 build_workflow.py --style "..." --lyrics-file song.txt --seconds 60 -o wf.json

--abc turns on the two-stage path (YuE2GenerateABC writes a melody + chord
score first, YuE2GenerateMusic follows it).
"""
import argparse
import json


def build(style, lyrics, seconds=60.0, seed=0, abc=False, mode="full", prefix="yue2/song",
          ckpt="yue2_3b_int8_convrot.safetensors"):
    g = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "3": {"class_type": "YuE2GenerateMusic",
              "inputs": {"clip": ["1", 1], "style": style, "lyrics": lyrics, "abc": ["2", 0] if abc else "",
                         "seed": seed, "mode": mode, "max_duration": float(seconds), "temperature": 1.0,
                         "top_p": 0.95, "top_k": 100, "repetition_penalty": 1.2}},
        "4": {"class_type": "EmptyYuE2LatentAudio", "inputs": {"seconds": ["3", 1], "batch_size": 1}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["3", 0]}},
        "6": {"class_type": "KSampler",
              "inputs": {"model": ["1", 0], "positive": ["3", 0], "negative": ["5", 0], "latent_image": ["4", 0],
                         "seed": seed, "steps": 32, "cfg": 1.0, "sampler_name": "dpm_2", "scheduler": "sgm_uniform",
                         "denoise": 1.0}},
        "7": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
        "8": {"class_type": "SaveAudioAdvanced", "inputs": {"audio": ["7", 0], "filename_prefix": prefix,
                                                            "format": "flac"}},
    }
    if abc:
        g["2"] = {"class_type": "YuE2GenerateABC",
                  "inputs": {"clip": ["1", 1], "style": style, "lyrics": lyrics, "seed": seed, "mode": mode,
                             "max_abc_tokens": 8192, "temperature": 0.7, "top_p": 0.9, "top_k": 30,
                             "repetition_penalty": 1.005, "penalty_window": 100}}
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--style", required=True)
    p.add_argument("--lyrics", help="lyrics text with [Verse]/[Chorus] tags")
    p.add_argument("--lyrics-file")
    p.add_argument("--seconds", type=float, default=60.0, help="max_duration; generation may stop earlier")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--abc", action="store_true", help="plan melody + chords first (two-stage)")
    p.add_argument("--mode", choices=["full", "melody"], default="full")
    p.add_argument("--prefix", default="yue2/song")
    p.add_argument("-o", "--out", default="-")
    a = p.parse_args()
    lyrics = open(a.lyrics_file).read() if a.lyrics_file else a.lyrics
    js = json.dumps(build(a.style, lyrics, a.seconds, a.seed, a.abc, a.mode, a.prefix), indent=2)
    print(js) if a.out == "-" else open(a.out, "w").write(js + "\n")


if __name__ == "__main__":
    main()
