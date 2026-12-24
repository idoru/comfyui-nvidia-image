# Ratified workflows

API-format ComfyUI workflows that have been **verified to run headlessly and reproducibly** on this
image, with the parameters and failure modes that were established while getting them working.
Timings were measured on an RTX PRO 6000 Blackwell Max-Q (96 GB) unless a doc says otherwise.

## Layout

| path | |
|---|---|
| `<family>/` | one directory per model family: `build_workflow.py` (graph builders + CLI), `<family>.md` (the doc), frozen default `*.json` graphs where they exist, `bench.py` (reproduces the doc's numbers), `suites.py` (experiment job lists), `assets/` (inputs) |
| `smoke.py` | runs **every workflow once**, as a test of a setup; `--validate` checks every graph against the server without running anything |
| `run.py` | runs the experiment suites in `*/suites.py` (resumable; jobs may consume other jobs' outputs) |
| `lib/` | shared code: `comfy_client.py` (submit + wait + timings), `lanes.py` (which server / output dir / GPU, from `../.env`), `graph.py` (hand-written graph helpers), `flatten.py` (UI-subgraph → API compiler), `validate.py` (static check against `/object_info`), `jobs.py` (job runner with dependencies), `fetch_assets.py` |
| `compare-site/` | generator for the static comparison site built from the bench results |

```bash
python3 smoke.py --validate        # first thing on a new box: all graphs vs the live server, no GPU work
python3 smoke.py --list            # one job per workflow, with their dependencies
python3 smoke.py                   # run them all (about an hour); --only REGEX for a subset
python3 run.py --list              # the experiment suites
```

Everything talks to a **lane**: `LANE=0` (default, :8188) or `LANE=1` (:8189), resolved from the repo's
`.env` (see `../.env.example`). `COMFY`, `HOST_OUT` and `GPU_INDEX` override the server URL, the
host output directory and the GPU sampled for peak VRAM.

### Inputs, and workflows that consume other workflows

Some workflows take another one's output: RelayVSR upscales a HyperFlow H3 Flash clip, BiRefNet cuts
out an Ideogram still, Direct3D-V3 is conditioned on an Ideogram clay render, and the Instant-Shave
IC-LoRA edits an LTX-2.5 t2v clip. Each such input is **checked in** under the consumer's `assets/`, so
every workflow can be reproduced on its own, and `smoke.py`/`run.py` use those copies by default.
`--regen` feeds consumers their producers' fresh outputs instead, testing the chain end to end;
`smoke.py --regen --update-assets` refreshes the checked-in copies.

Third-party inputs (Comfy-Org template inputs, model-card samples) are not checked in: each family's
`assets/fetch.txt` pins them by URL and sha256, and `lib/fetch_assets.py` downloads them into
`assets/fetched/` on first use (`make assets` from the repo root fetches all of them).

Every workflow here was proven by actually generating video and checking the result with
`ffprobe`/`ffmpeg` — correct frame count and duration, a real audio stream, non-black, non-frozen,
and distinct output per seed. Nothing is included on the strength of "the graph submits without
errors".

## Index

| workflow | mode | default output | time | doc |
|---|---|---|---|---|
| `minimax-h3/minimax_h3_t2v.json` | text→video | 864x480, 5.2 s | 62–77 s | [doc](minimax-h3/minimax_h3_t2v.md) |
| `minimax-h3/minimax_h3_i2v.json` | still→video | 704x576, 5.2 s | 69–70 s | [doc](minimax-h3/minimax_h3_i2v.md) |
| `minimax-h3/minimax_h3_r2v.json` | references→video | 864x480, 5.2 s | 76–85 s | [doc](minimax-h3/minimax_h3_r2v.md) |
| `ltx-2.5/ltx25_t2v_single_stage.json` | text→video | 960x544, 5.0 s | **17–18 s** | [doc](ltx-2.5/ltx25_t2v_single_stage.md) |
| `ltx-2.5/ltx25_t2v_two_stage.json` | text→video | **1920x1088**, 5.0 s | 58–61 s | [doc](ltx-2.5/ltx25_t2v_two_stage.md) |
| `ltx-2.5/ltx25_i2v_single_stage.json` | image→video | 960x544, 5.0 s | ~19 s | [doc](ltx-2.5/ltx25_i2v_single_stage.md) |
| `ltx-2.5/ltx25_i2v_two_stage.json` | image→video | **1920x1088**, 5.0 s | ~62 s | [doc](ltx-2.5/ltx25_i2v_two_stage.md) |

The three H3 entries are **one graph with three conditioners**. t2v is the base and is documented
in full; the other two are written as differences from it. i2v adds a still on the *same* node's
optional `first_frame` (or `last_frame`) and needs no extra model. r2v is the odd one — a
**different checkpoint**, `ref2va` rather than `fl2va`, which does not co-reside with it.

For t2v, the `LiteCaH3` node makes 40 or 50 steps 2.4–2.9× faster: 56 s for 50 steps at 864x480,
versus 64 s for plain 20 steps ([details](minimax-h3/minimax_h3_t2v.md#liteca-4050-steps-in-less-time-than-20)).

### LTX-2.5 IC-LoRA — conditioned and controlled generation

Six task adapters on the same LTX-2.5 base. Each takes a reference — a video, a still, a mask, a
sheet — and constrains the generation to it. All six were ratified with a **control-efficacy test**,
not just a "did it run" check; each doc shows the measurement.

| workflow | mode | default output | time | doc |
|---|---|---|---|---|
| `ltx-2.5/ltx25_iclora_union_control.json` | video → structural control | 1536x1152, 5.0 s | 55–87 s | [doc](ltx-2.5/ltx25_iclora_union_control.md) |
| `ltx-2.5/ltx25_iclora_outpaint.json` | video → wider canvas | 1344x768, 5.0 s | 46–80 s | [doc](ltx-2.5/ltx25_iclora_outpaint.md) |
| `ltx-2.5/ltx25_iclora_v2v_shave.json` | video → beard removed | 960x544, 5.0 s | **33–55 s** | [doc](ltx-2.5/ltx25_iclora_v2v_shave.md) |
| `ltx-2.5/ltx25_iclora_motion_track.json` | still + drawn tracks → video | 1024x576, 5.0 s | 26–52 s | [doc](ltx-2.5/ltx25_iclora_motion_track.md) |
| `ltx-2.5/ltx25_iclora_inpaint.json` | video + mask → region replaced | 1024x576, 5.0 s | 24–51 s | [doc](ltx-2.5/ltx25_iclora_inpaint.md) |
| `ltx-2.5/ltx25_iclora_ingredients.json` | reference sheet → video | 960x544, 5.0 s | 58–68 s | [doc](ltx-2.5/ltx25_iclora_ingredients.md) |

All thirteen generate **video and audio jointly** — but the three video-driven IC-LoRAs
(shave, inpaint, outpaint) *freeze the source audio* instead of generating it, so their source must
carry an audio stream and their output sounds like their input. The other ten generate audio, and
their prompts should describe the sound.

### Few-step video, 8–16 MP images, video upscaling

| workflow | mode | default output | time | doc |
|---|---|---|---|---|
| `hyperflow-h3-flash/hyperflow_h3_flash_t2v.json` | text/still→video (H3, 6 steps) | 864x480, 5.2 s | **27 s** (4 steps: 20 s) | [doc](hyperflow-h3-flash/hyperflow_h3_flash_t2v.md) |
| `pi-h3/build_workflow.py` | text/still→video (H3 + pi-H3 adapter, 2 / 4 steps, Spark-Attn: core `BlockSparseAttention` since 0.48.0) | 864x480, 5.2 s | **6.1 s** (4 steps: 10.2 s) | [doc](pi-h3/pi_h3.md) |
| `p-h3-image/p_h3_image_t2i.json` | text→image, image edit | 2912x2912 (8 MP) | 13.4 s | [doc](p-h3-image/p_h3_image_t2i.md) |
| `minimax-h3-image/minimax_h3_image_t2i.json` | text→image | 4096x4096 (16 MP) | 19.5 s (4 MP: 4.4 s) | [doc](minimax-h3-image/minimax_h3_image_t2i.md) |
| `regen-2k/build_workflow.py` | 1344x768 H3 draft → 2560x1440 regeneration (Open-H3-Regenerate-2K, 3 steps, Spark-Attn; `build_ic` = the IC variant, faithful to the draft, 360 s) | 2560x1440, 5.2 s | 141 s (+ draft; pi-H3 4-step: 28 s) | [doc](regen-2k/regen_2k.md) |
| `relayvsr/relayvsr_x4.json` / `relayvsr_x2.json` | video→video upscale | x4 / x2 of the input | 18.5 s (x4 of 864x480) | [doc](relayvsr/relayvsr.md) |

Each directory has a `bench.py` that reproduces the comparison numbers in its doc
(Flash vs H3; pi-H3 vs H3 and Flash; Regenerate-2K vs RelayVSR; P-H3-Image and MiniMax-H3-Image vs FLUX.3 Klein / Z-Image Turbo / Krea-2 Turbo; RelayVSR vs RealESRGAN / lanczos).

### Image upscaling, talking avatars, 3D assets (builders, not frozen JSON)

| builder | mode | default output | time | doc |
|---|---|---|---|---|
| `image-upscale/build_workflow.py` | image upscale: SeedVR2 3B/7B/7B-sharp, RelayVSR, Kandinsky ImageSR 2.0, PiD 1.5, ESRGAN | x2 / x4 | 0.8–4.8 s per 4 MP | [doc](image-upscale/image_upscale.md) |
| `image-upscale/build_video_workflow.py` | video upscale with SeedVR2 or Kandinsky VSR 2.0 (vs RelayVSR) | x2 (K6: x2 / x2.25 / x4) | 53–58 s (SeedVR2 7B), 150–220 s (Kandinsky), 864x480 clip; RelayVSR 6 s | [doc](image-upscale/image_upscale.md) |
| `longcat-avatar/build_workflow.py` | still + speech → talking video (LongCat-Video-Avatar 1.6) — open PR #17831, applied as an image patch | 576x768, 93 + 80·n frames @ 25 fps | 54 s per 3.7 s segment | [doc](longcat-avatar/longcat_avatar.md) |
| `3d/build_workflow.py` | image/views/video → 3D: Hunyuan3D 2.0/2.1, Pixal3D/TRELLIS.2 + remesh/decimate/UV/PBR bake, UltraTex, Idol/TripoSplat splats, MoGe-2 scenes, SAM 3D Body rigs | GLB / SPZ / BVH | 2–89 s | [doc](3d/3d.md) |
| `ideogram-4.6/build_workflow.py` | text→image and reference edits (Magic Prompt, Snapback) | ~1–4 MP | 3.4 s (Magic Prompt 14 s) | [doc](ideogram-4.6/ideogram_4.6.md) |
| `birefnet-v2/build_workflow.py` | background removal, v1 vs v2 DIS5K / lite / HRSOD / COD | RGBA + mask | 0.5 s | [doc](birefnet-v2/birefnet_v2.md) |
| `ming-image/build_workflow.py` | design text→image (incl. RGBA) and RGBA layer decomposition | 2048² / N layers | 17 s / 58 s | [doc](ming-image/ming_image.md) |
| `pan2/build_workflow.py` | PAN2 / FastPAN2: world-state caption (+ start image) → video | 1248x704, 5 s | 37 s (full PAN2 376 s) | [doc](pan2/pan2.md) |
| `wan-animate-2/build_workflow.py` | character + driving video → motion transfer | driver length | 91 s | [doc](wan-animate-2/wan_animate_2.md) |
| `3d/build_workflow.py` `direct3d_v3()` | Direct3D-V3: Pixal3D mesh + clay render → refined geometry | GLB | 52–205 s | [doc](3d/3d.md#direct3d-v3-mesh-refinement-native-comfyui-0480) |
| `tatami/build_workflow.py` | Comfy Tatami: texture → basecolor / normal / height / roughness / AO (seamless), and text → texture → maps (ComfyUI 0.49) | 5 × 2048² PNG | 21 s (+ 5 s H3-Image texture) | [doc](tatami/tatami.md) |
| `pfp/render.py` | profile-picture collection: 800 characters x 4 styles, by 12 text-to-image configurations | 3,200 x 1024² | 1 h 19 min on both GPUs (0.9–10.6 s each) | [doc](pfp/pfp.md) |

## Quick start

```bash
cd workflows/ltx-2.5                          # LANE=1 for the second lane
./run.sh "A wide shot of a calm ocean wave rolling onto a sandy beach. Sound of surf." 111111

# IC-LoRA: one wrapper per workflow, each pinning its verified asset and knobs
./assets/upload_assets.sh                     # after any container recreate
./run_union_control.sh "A forward camera move through a narrow canyon of red sandstone walls. \
Sound of wind and gravel." 7102
```

```bash
cd workflows/minimax-h3
./run.sh "..." 202601 --mode i2v --first-frame assets/h3_i2v_sarychev_704x576.png \
    --width 704 --height 576
./run.sh "... the object from <Picture 1> in the place shown in <Picture 2> ..." 303001 \
    --mode r2v --ref-image assets/h3_r2v_sunflowers_576x736.png \
                --ref-image assets/h3_r2v_ninthwave_800x512.png
```

Each directory carries the same three helpers:

| file | purpose |
|---|---|
| `run.sh` | prompt + seed → submits, waits, prints the **host** output path, wall-clock, peak VRAM |
| `verify.sh` | exits 0 on PASS, 1 on all-black / frozen / undecodable |
| `build_workflow.py` | regenerates the JSON for any parameter set |

`minimax-h3/run.sh` takes `--mode t2v|i2v|r2v` and infers it from the reference flags if you omit
it; every media path it is given is uploaded before submission, so those recipes survive a
container recreate without `upload_assets.sh`. It also carries two checks of its own:

| file | purpose |
|---|---|
| `checks/keyframe_psnr.sh` | i2v: first- or last-frame PSNR against the still it was anchored to |
| `checks/palette_match.py` | r2v: colour-signature similarity between a reference and an output |

The LTX-2.5 directory carries five more for the IC-LoRA set:

| file | purpose |
|---|---|
| `run_iclora.sh` | generic runner — `run_iclora.sh <workflow> "prompt" <seed> [flags]`; also reports min host RAM |
| `run_<workflow>.sh` | six thin wrappers pinning each workflow's verified asset and knobs |
| `build_iclora_workflow.py` | the six builders, on top of `../lib/flatten.py` |
| `control_checks/` | the control-efficacy tools: `corr.py`, `region.py`, `centroid.py`, `mkdepth.py` |

`../lib/validate.py` statically checks any API JSON against the live `/object_info`.

Both directories carry an `assets/` holding the prepared public-domain / CC0 inputs, their
provenance in `SOURCES.md`, a `prep_assets.sh` that rebuilds them from their sources, and an
`upload_assets.sh` that uploads them over HTTP — **lane 0's `ComfyUI/input` is in the container's
writable layer and is wiped by a recreate**, so re-run that after one. `ltx-2.5/run_iclora.sh` and
`minimax-h3/run.sh` both upload on every run, so only direct JSON submission needs it.
`ltx-2.5/assets/iclora_shave_960x544.mp4` is the one input a workflow generated
(`make_shave_source.sh`, LTX-2.5 t2v).

The checked-in `.json` files are the default-parameter snapshots.

## Submitting without the helper scripts

**The `.json` files stand on their own.** They are already in ComfyUI's API format — a flat
`{node_id: {class_type, inputs}}` dict, no subgraphs, no frontend state — so the entire loop is
plain HTTP against a ComfyUI server and needs none of the scripts in this repo, no Docker access
and no shared filesystem. What follows is the whole contract; it was run end to end as written.

```bash
export COMFY=http://127.0.0.1:8188        # wherever the server is

# 1. Upload any input the graph names. Skip for t2v -- it reads no files.
#    Videos and audio go through this same endpoint despite its name.
curl -s -F "image=@assets/h3_i2v_sarychev_704x576.png" -F "overwrite=true" "$COMFY/upload/image"

# 2. Set your knobs. See "Finding the knobs" below for where the node ids come from.
jq '.["104"].inputs.prompt      = "your prompt here"
  | .["15"].inputs.noise_seed   = 12345
  | .["92"].inputs.filename_prefix = "video/my_run"' \
  minimax_h3_i2v.json > my_run.json

# 3. Submit. The response carries the prompt_id you poll on.
PID=$(curl -s -X POST "$COMFY/prompt" -H 'Content-Type: application/json' \
      -d "{\"prompt\": $(cat my_run.json)}" | jq -r .prompt_id)

# 4. Wait. The job is queued; /history stays empty until it finishes.
until [ "$(curl -s "$COMFY/history/$PID" | jq 'length')" != "0" ]; do sleep 3; done

# 5. Read the result.
curl -s "$COMFY/history/$PID" | jq -r --arg p "$PID" \
  '.[$p] | .status.status_str, (.outputs[] | (.images // []) + (.videos // []) | .[]
                                | "\(.subfolder)/\(.filename)")'

# 6. Download it -- no filesystem access required.
curl -s "$COMFY/view?filename=my_run_00001_.mp4&subfolder=video&type=output" -o out.mp4
```

A rejected graph returns **HTTP 400 with a per-node explanation** of what was wrong — read the
body, it is specific. The commonest cause is step 1 skipped: `LoadImage.image` and
`LoadVideo.file` are validated against the server's `input/` directory, so a graph naming a file
that is not there is rejected before it reaches the GPU.

Three things that will catch you here:

- **`SaveVideo` reports its output under `outputs[].images`, not `.videos`.** A filter looking
  only at `.videos` silently finds nothing on a successful run. The snippet above reads both.
- **`filename_prefix` is relative to the server's own output directory**, and ComfyUI appends
  `_00001_` and the extension. `video/my_run` becomes `video/my_run_00001_.mp4`.
- **`/prompt` accepts only this flat API format.** It will not take a workflow exported from the
  UI's save dialog — that is a different, subgraph-bearing format, and ComfyUI ships no converter
  between them. Producing these files is the work this directory preserves.

### Finding the knobs

Node ids are stable per file but **differ between workflows**, so read them out of the file you
actually have rather than copying ids from another one:

```bash
jq -r 'to_entries[] | .key as $id | .value.class_type as $c
       | (.value.inputs | to_entries[]? | select(.value|type!="array")
          | select(.key|test("prompt|^text$|seed|width|height|length|steps|^image$|file$|filename_prefix|strength"))
          | "\($id)\t\($c)\t\(.key) = \(.value|tostring|.[0:55])")' workflow.json | column -t -s$'\t'
```

Anything printed is a literal you may edit. Anything **not** printed is a link between nodes
(`["6", 0]` = output slot 0 of node 6) and must be left alone. For the three H3 workflows:

| knob | t2v | i2v | r2v |
|---|---|---|---|
| prompt, width, height, length | node `104` | node `104` | node `104` |
| seed | node `15` `noise_seed` | node `15` | node `15` |
| steps, scheduler | node `9` | node `9` | node `9` |
| output name | node `92` `filename_prefix` | node `92` | node `92` |
| input still | — | node `200` `image` (`201` = last frame) | — |
| reference images | — | — | nodes `210`, `211` — **order is meaning**, see below |

Two traps the discovery command is there to catch:

- **LTX-2.5 puts its prompt in `CLIPTextEncode.text`, not in a `prompt` input** — and carries a
  second, empty one for the negative. H3 puts it directly on its conditioner node. There is no
  single node id for "the prompt" across this repo.
- **The IC-LoRA graphs have two `RandomNoise` nodes.** Editing one seed and not the other gives
  you a half-changed result rather than an error.

### What the recipient still needs

The JSON names its models by filename; it does not carry them. Each doc's **Requirements** table
lists exactly which files must be present and **which category directory** each belongs in —
that placement is load-bearing, not cosmetic (see fact 4). `lib/validate.py --server $COMFY
<file.json>` checks a graph against a live server's `/object_info` and will tell you which model,
node class or input is missing before you spend a GPU-minute finding out.

`run.sh` and the benches find the server, the host output directory and the GPU to sample from the
lane settings in the repo's `.env` (`LANE`, or `COMFY` / `HOST_OUT` / `GPU_INDEX` directly), so they
work against any server; `verify.sh` additionally needs filesystem access to the output, which step 6
above replaces.

## Choosing between them

**Reach for LTX-2.5 first — but for economics, not picture quality.**

Both models' portfolios were re-scored through an identical critic pipeline. The means were
**4.17 (H3) vs 4.11 (LTX-2.5)** — indistinguishable. Earlier per-clip figures suggesting H3 ranged
4.3–5.4 were single noisy calls with the best revision kept; the critic's own repeatability is
sd ≈ 0.2, range 0.5, so **differences under 0.5 are noise.** Do not choose between these models on
picture quality.

The real difference is throughput: LTX-2.5 renders **2.02x the pixels in a quarter of the time —
about 8.7x finished pixels per GPU-second** — and has a demonstrated ability to hold a human face
for 5 s, which H3 has never been shown doing.

**i2v is no longer a reason to pick LTX-2.5.** H3's i2v path is now ratified and measured, and its
anchor is the stronger of the two: frame-0 PSNR against the input still is **33.9 dB versus 11.0 dB
for a t2v control at the same prompt and seed — a 22.8 dB gap**, against LTX-2.5's 16 dB. H3 also
has two capabilities LTX-2.5 has no equivalent of here: a `last_frame` anchor (measured at 34.0 dB
on the closing frame) and **r2v**, which carries the *subject* of up to nine reference pictures
into a shot it invents. The trade is speed, as always — H3's i2v costs ~70 s against LTX-2.5's
~19 s.

**Note:** LTX-2.5's `CFGGuider` does *not* give it a usable negative-prompt advantage over H3's
`BasicGuider`. Negative prompts are **inert at the default cfg 1.0** (measured). Treat both models
as having no working negative prompt at tuned settings.

**H3's distinguishing feature is its prompt format** — a look paragraph, a timecoded storyboard,
and an explicit `Audio:` line — and its own trained aesthetic. Worth using when you want that.

**Seed beats wording.** Across both portfolios the seed was the dominant lever: it drove lighting
compliance, composition and amount of motion, while prompt rewrites frequently regressed. Sample
seeds before rewriting. In **H3 r2v the seed goes further still** and decides whether the workflow
*works*: two of three ratified seeds ignored the second reference and replayed the first one
almost verbatim (fact 15).

For LTX-2.5, iterate seeds on **single-stage** and re-render keepers with `--two-stage`: stage 2 is
a *refinement, not a re-roll*, so at a fixed seed the composition holds and the cheap preview is a
faithful preview.

## Facts that will bite you

Established the hard way; each cost real debugging time.

1. **ComfyUI 0.32.0+ is mandatory for LTX-2.5.** It cannot run on 0.30.0 — the Gemma4 text encoder
   fails to unpack against core's hardcoded Gemma3, the 2.5 video VAE is a new diffusion-decoder
   format, and `comfy_kitchen` < 0.2.28 lacks `na3d`. The image pins this via `ARG COMFYUI_VERSION`;
   comfy-cli otherwise defaults to `nightly` and core's version becomes an accident of build date.

2. **Frame counts sit on per-model grids, and they differ.**
   H3 requires `length % 17 == 5` (124, 175, 243, 362). LTX-2.5 requires `length % 8 == 1`
   (25, 121, 241), capped at 1000 frames. Off-grid values are rejected.

3. **Distilled "steps" are sigma *lists*, not counts** (LTX-2.5: 8 stage 1, 3 stage 2). Raising the
   number is not a quality dial. Trimming to 5 is a valid fast preview but visibly loses motion.

4. **The LTX spatial upscaler loads from `latent_upscale_models`**, a category registered by
   ComfyUI-LTXVideo — *not* core's `upscale_models`. Placed in the wrong one it silently will not
   be found.

5. **These templates are subgraph-based, and their inner widget values lie.** Where a node's input
   has a `widget` key *and* a non-null `link`, the real value arrives over the link and the widget
   string is dead. Observed: a `UNETLoader` reading `dev` where the real value is `distilled`, and a
   "Load VAE - Video" node whose widget names the *audio* VAE. Never read model requirements off
   `widgets_values`. `build_workflow.py` resolves this correctly; regenerate rather than hand-edit.

6. **ComfyUI has no UI→API converter.** `/prompt` accepts only flat API format. These JSONs are
   hand-flattened from the shipped UI templates — that is the work this directory preserves.

7. **VRAM is not the constraint; wall-clock and host RAM are.** LTX-2.5 sits flat at ~75 GiB of the
   96 GiB card regardless of resolution. Host RAM (~31 GiB on the test machine, often 1–5 GiB free) is what actually
   bites: run one generation at a time. Each lane sees only its own GPU, so monitor the host GPU it
   runs on: **`nvidia-smi -i $GPU_INDEX`** (`COMFY_GPU` in `.env`) — the others read zero.

8. **LTX-2.5 and H3 do not co-reside in VRAM.** ComfyUI evicts between them, costing a model reload.
   Neither do **H3's own two checkpoints**: t2v/i2v run on `minimax_h3_fl2va_*` and r2v on
   `minimax_h3_ref2va_*`, so alternating r2v with the other two pays a 21 GB reload every switch.
   Batch runs by mode.

9. **A shipped LoRA strength is not evidence that the LoRA does anything.** The Instant-Shave
   IC-LoRA at the template's own `strength_model 1.0` — and at 1.2 — is a **measured no-op**: the
   beard is not removed, at any prompt including the empty prompt the template itself ships. It
   needs **1.4–1.6**. Every other IC-LoRA here ships at 1.0 and was only ever *demonstrated* to
   work at 1.0, never shown to be optimal there. Check the effect, not the setting.

10. **IC-LoRA reference geometry is on a 32 *or* 64 grid, and the resize *floors*.**
    `LTXICLoRALoaderModelOnly` reads `reference_downscale_factor` from the LoRA's safetensors
    metadata; the graph computes `multiple = factor * 32`. Union-Control and Motion-Track are
    factor 2 → **64**; a 544-tall input silently becomes 512 and the aspect shifts. The prepared
    assets are pre-scaled so every resize is a no-op, which is why their geometries look oddly
    specific.

11. **Three IC-LoRAs freeze the source audio instead of generating it.** V2V-Shave, Inpaint and
    Outpaint run `GetVideoComponents → VAEEncodeAudio → LTXVSetAudioRefTokens`, so a source with no
    audio stream fails at `VAEEncodeAudio`. A **silent** AAC track is accepted (verified) — and
    produces a silent output (−91 dB). Frozen means frozen.

12. **The IC-LoRAs are LTX-2.3 adapters on an LTX-2.5 base.** Every file is `ltx-2.3-*` with
    `model_version` 2.3 in its metadata. That is what the templates ship, and all six work, but it
    is a cross-version pairing and the first thing to suspect if output looks systematically off.

13. **Outpaint colorises what it invents, and it comes out green.** On a monochrome source the
    synthesised margin picks up a measurable green cast (U/V ≈ 126.5 against 128 neutral) in a
    ~150 px band inside each seam. It is **seed-invariant**, so the template's "try another seed"
    remedy does not work, and it is **not a green fill leaking through the mask** — the pad region
    measures neutral grey before diffusion. Inpaint on a colour source showed none of it.

14. **H3's two keyframe inputs resize differently, and one of them distorts.**
    `MiniMaxH3ImageToVideo` scales `first_frame` with `crop="disabled"` — **a plain stretch** to
    `width` x `height` — but `last_frame` with `crop="center"`, an aspect-preserving cover-crop.
    A 16:9 still on a 4:3 canvas is silently squashed for the whole clip. Crop the still to the
    generation aspect yourself; `minimax-h3/assets/prep_assets.sh` does, which is why
    `h3_i2v_sarychev_704x576.png` has the geometry it has.

15. **H3 r2v's seed decides whether it composes or copies.** At two of three ratified seeds, the
    same prompt and the same two references produced a near-reproduction of `<Picture 1>` —
    background, wall and all — with the second reference ignored entirely. Both pass every
    mechanical check and are near-still. Colour similarity to the reference *rose* from 0.20 to
    0.71 doing it, so **a high transfer score is what failure looks like here**; read it next to a
    frame strip, never alone.

16. **`<Picture i>` ordinals are positional, and detaching one renumbers the rest.** They are
    1-based per type in **connection order**, and the autogrow slot *number* carries no meaning:
    a graph holding only `ref_images.ref_image_1` behaves identically to one holding only
    `ref_images.ref_image_0` (measured — same shot, palette 0.0766 vs 0.0767). So removing the
    first reference promotes the second to `<Picture 1>`, and a prompt saying "the object from
    `<Picture 1>`" silently starts describing a different picture. Nothing errors.

17. **`ref_image_size="max"` is a no-op on a reference that was pre-sized for `"match"`.** Both
    modes scale **down only**; `max` targets a 2048 px short edge, so a 576 px asset is left
    untouched and the mode costs and changes nothing (measured: 76 s either way, same shot). The
    tooltip's "several times slower" warning applies to large references only.

## A caveat that applies to everything here

**No audio produced by these workflows has ever been assessed for quality.** Every clip carries a
verified non-silent, non-clipping stereo AAC track — with the single exception of Outpaint, whose
frozen source audio is silent by construction here — and that is the entire extent of what is
known. The audio is a real part of the output; if it matters to you, listen to it yourself.

Similarly, several parameters are wired and parameter-faithful but **untested**: `cfg` away from
1.0, negative prompts, alternate samplers, `img_strength`, `--guide-strength` on every IC-LoRA, the
mask and blend dilations, the `--enhance` prompt rewriter, and — in H3 r2v — reference **video**
and **audio**, both of which have geometry and encode paths that reference images never touch.
Each doc flags these explicitly rather than implying coverage.

**"It ran" is not "it worked."** Every IC-LoRA doc separates the two, and so do the two new H3
docs: the mechanical checks (frame count, duration, audio stream, not-black, not-frozen, three
seeds) and a **control-efficacy check** designed for that workflow — depth-map correlation against
a no-control baseline, invented pixels against recovered ground truth, per-region change against
the source, motion centroid against the drawn track, keyframe PSNR against a same-seed t2v control,
reference ablation against a same-seed no-reference baseline. One workflow passed every mechanical
check while doing nothing at all (see fact 9). That is exactly the failure a "did it run" check
cannot see.

**And an efficacy check has its own blind spot.** H3 r2v's colour instrument confirmed the first
reference at 6x separation and read *flat* on the second — whose contribution was subject matter,
not palette, which a histogram cannot see. A one-sided instrument is still worth having; just do
not read its silence as a negative result. The ablation, not the number, is what carries that
claim.
