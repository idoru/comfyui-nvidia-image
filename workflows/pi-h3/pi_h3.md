# pi-H3 — MiniMax-H3 in 2 or 4 steps (t2v / i2v / FLF2V, with audio)

**Files:** `build_workflow.py` (API builder), `bench.py` (comparison runs)
**Status:** ratified. 42 headless runs across 4 configs, 0 failures, and every clip passes `../minimax-h3/verify.sh`.
**Upstream:** [Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3) adapters, loaded through
[ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) (pinned in `snapshot.json`, e0ca46f; doc:
`docs/piH3.md`). **Since ComfyUI 0.48.0 the builder uses core `BlockSparseAttention` spark-attn (`--attn native`, 6.81 s for 2 steps, same as the
node below); the Spark-H3 attention node fails on 0.48.0** (see [Spark-Attn](#spark-attn-the-spark-h3-node-vs-core-spark-attn-comfyui-0480) below). Originally measured with [Spark-H3](https://github.com/zechengtang/Spark-H3) 0.2.0 sparse attention (installed by the
Dockerfile for SM86/89/120).

pi-H3 distills H3's `fl2va` transformer into a policy-based few-step sampler. It ships as an **adapter on the stock
`minimax_h3_fl2va_pruned_int8_convrot` UNET**, so there's no new base checkpoint. The graph is
[MiniMax-H3 t2v](../minimax-h3/minimax_h3_t2v.md) (same text encoder, VAEs and `MiniMaxH3ImageToVideo`), flattened from
upstream's `pi-H3-DWD-Spark-SM120.json` with its two subgraphs inlined:

| H3 | pi-H3 |
|---|---|
| `UNETLoader` → model | `UNETLoader` → `Load LakonLab Adapter` → `MiniMaxH3SigmaShift` 12/3 → `MiniMaxH3SparkAttentionSM120` (`speed`) |
| `BasicScheduler` 20 steps | `pi-Flow Scheduler` 2 or 4 steps, `max_raw_t` 0.93 / 0.96, `final_step_size_scale` 0.6 |
| `res_multistep` | `euler` |
| `VAEDecode` (video VAE) | `DWD Decode` (DWD adapters predict pixels at the last step; no VAE decode) |

There's no CFG in either graph. i2v and FLF2V work as in H3: pass `--first-frame` and/or `--last-frame`.

## Usage

```bash
scripts/fetch_models.sh --only pih3          # 5.1 GiB: 2/4-step DWD (int8_convrot) + non-DWD adapters
python3 build_workflow.py --prompt "..." --seed 1 --width 864 --height 480 --steps 4 -o wf.json
python3 ../lib/comfy_client.py wf.json
../minimax-h3/verify.sh <output.mp4>
```

`--no-dwd` uses the non-DWD adapter and decodes with the video VAE. `--attn dense` drops Spark-Attn (use it on
GPUs without a Spark-H3 build). The non-DWD adapters share a basename upstream, so they live in
`pi-h3/loras/pi_h3_{2,4}step_adapter/`.

## Measured (RTX PRO 6000 Max-Q, warm, server exec time, 5.2 s / 124-frame clips)

| config | t2v 864x480 (7 scenes) | i2v / FLF2V 704x576 | 1344x768 (3 scenes) | peak VRAM* |
|---|---|---|---|---|
| H3 (20 steps, from the HyperFlow bench) | 63.7 s | 68.9 s | 248.9 s | 49.1 GiB |
| Flash 6 steps (same) | 27.0 s | 28.7 s | 88.1 s | 45.1 GiB |
| **pi-H3 4 steps** (DWD, Spark) | **10.2 s (6.3×)** | 12.3 s | **25.9 s (9.6×)** | 46.9 GiB |
| **pi-H3 2 steps** (DWD, Spark) | **6.1 s (10.4×)** | 8.8 s | 14.5 s** (17×) | 46.9 GiB |
| pi-H3 2 steps, VAE decode | 10.7 s | 11.4 s | — | 48.0 GiB |
| pi-H3 2 steps, dense attention | 8.0 s | 9.6 s | — | 43.4 GiB |

\* Whole card, including whatever else is resident on GPU 1.
\** Median. The first 1344x768 run took 23.2 s (a one-off at a new sequence length), so the mean is 17.4 s.

DWD is a real saving: the VAE decode is ~4.6 s of a 10.7 s clip at 864x480. Spark-Attn saves 1.9 s per clip at
2 steps. Cold start (model load) adds 8–10 s.

## Quality

The side-by-side comparison is at `output/newmodels-compare/pih3.html`, served on :8092, next to the H3 and Flash runs of
the same prompts and seed.

- **Keeps H3's directed action and camera, which Flash loses.** Both step counts perform the wok toss, and the
  Sarychev i2v executes the full push-in.
- **Keyframe adherence drops.** FLF2V first/last-frame PSNR is 32.3/32.3 dB at 4 steps and 30.4/30.8 at 2 steps,
  against H3 34.3/33.7 and Flash 33.4/32.4.
- **2 steps drifts on object shape.** The potter's bowl grows into a vase. 4 steps holds it.
- **Freer with camera direction.** On the drummer, the slow dolly-in becomes tight close framing, and the club and
  spotlight are lost.
- DWD vs VAE decode, and Spark vs dense attention, give the same composition class. Choose them on speed.

**Use** 4 steps (DWD + Spark) by default and 2 steps for drafts. Use H3 itself when the clip must hit keyframes
exactly.

## Spark-Attn: the Spark-H3 node vs core spark-attn (ComfyUI 0.48.0)

Same GPU and lane (where the 0.47.0 numbers were measured), warm runs:

| | Spark-H3 node, 0.47.0 | core spark-attn 20 %, 0.48.0 | dense, 0.47.0 | dense, 0.48.0 |
|---|---|---|---|---|
| pi-H3 2-step, 9 HyperFlow scenes (mean) | 6.71 s | **6.81 s** | 8.34 s | 8.58 s |
| Regenerate-2K refine, 3 H3 drafts at 2560x1440 | 139–145 s | **133–141 s** | 390–391 s | 393–394 s |
| Regenerate-2K PSNR vs that version's dense (fox / wok / crosswalk) | 37.9 / 35.8 / 30.6 dB | **38.5 / 36.6 / 30.7 dB** | — | — |

The Spark-H3 attention node (`MiniMaxH3SparkAttentionSM120`) fails on 0.48.0 (`SparseAttnPatch.__init__()
missing … 'spark_attn'`). Core spark-attn matches its speed and is slightly closer to dense, so it replaces the
node: the `pi-h3` and `regen-2k` builders default to it (`--attn native`). The configs in `bench.py` and
`../regen-2k/bench.py` that still name `attn="spark"` / `"speed"` reproduce the 0.47.0 numbers and fail on 0.48.0.
Spark-H3 stays installed for `Save/LoadMiniMaxH3AVLatentCache`, which regen-2k needs. The other card measured
both 0.48.0 configs about 20 % slower (8.3 s / 10.3 s on pi-H3): that is the card, not the version, so compare
GPUs only against themselves.

**Style coverage (2026-12).** The four style prompts of `../hyperflow-h3-flash/bench.py` (`anime`, `surreal`,
`fantasy`, `scifi`) run as `pi4_native` / `pi2_native` (core spark-attn on 0.48.0; `pi4_native` is new in
`bench.py`). The 0.47.0 Spark-H3 configs (`pi2`, `pi4`) fail on 0.48.0, as above, so these prompts have no
Spark-H3 columns.
