# Comfy Tatami: texture → PBR material maps (native, ComfyUI 0.49.2)

[Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami) (released 2026-12-17) is five
LoRAs on Qwen-Image-Edit-2509, each of which turns a texture image into one PBR map: **basecolor,
normal, height, roughness, AO**. Each map takes a single noise-free euler step from σ 0.5 on the input,
encoded with a Marigold v2 VAE. It is a Marigold-style monocular estimator, fine-tuned for flat
textures. Samples and an interactive lit viewer: `tatami.html` on the comparison site.

Needs **ComfyUI ≥ 0.49.0** (PR #18431): `SeamlessTiling`, `SeamlessTilingVAE`, `ImageOffset` and the
`img_to_img_velocity` mode of `ModelSamplingAuraFlow`. The image pins 0.49.2.

## Run

    scripts/fetch_models.sh tatami          # 28 GB into <models>/tatami/, mapped in extra_model_paths.yaml
    python3 workflows/tatami/build_workflow.py image rock.png > wf.json           # texture -> 5 maps
    python3 workflows/tatami/build_workflow.py image photo.jpg --no-seamless      # a photo that does not tile
    python3 workflows/tatami/build_workflow.py text "Seamless tileable texture, ..." > wf.json  # H3-Image texture, then maps
    python3 workflows/run.py tatami --lane 0                                       # the 51-job suite behind the site page

The builders mirror the templates `image_tatami_i2mat` and `image_tatami_t2mat` (workflow_templates
0.11.139) node for node:

| map | LoRA | Marigold v2 task (VAE + stored conditioning) | post-process | saved as |
|---|---|---|---|---|
| basecolor | `comfy_tatami_basecolor` | albedo | `MarigoldV2PostProcess` albedo | 8-bit RGB |
| normal | `comfy_tatami_normal` | normals | normals | 8-bit RGB, **OpenGL (+Y green)** |
| height | `comfy_tatami_height` | depth_log_stage2 | depth | **16-bit grey**, white = high |
| roughness | `comfy_tatami_roughness` | albedo | none | 8-bit grey, white = rough |
| AO | `comfy_tatami_ao` | depth_log_stage2 | none | 8-bit grey |

The shared model chain is `UNETLoader(qwen_image_edit_2509_int8_convrot)`, then `SeamlessTiling`, then
`ModelSamplingAuraFlow(shift 1.73, sampling=img_to_img_velocity)`. `sampling` is an *optional, advanced*
input: leave it at `flow` and the maps come out wrong. The text front end is MiniMax-H3-Image int8 at
2048², 6 steps, cfg 1, euler/simple, behind its own `SeamlessTiling` / `SeamlessTilingVAE`.

`SaveImageAdvanced` names files `<prefix>_NNNNN.png`, without SaveImage's trailing underscore.

## Measured (RTX PRO 6000 Blackwell, models loaded, `m048/tatami.json`)

| step | time |
|---|---|
| H3-Image seamless texture, 2048², 6 steps | 5.3 s (first, cold: 15.5 s) |
| texture → 5 maps, 2048² | **20.9 s** median (20.0–23.7) |
| one map alone | 4.1 (AO, roughness) – 5.0 s (basecolor) |
| texture → 5 maps at 1024² / 4096² | 9.7 s / 157 s |
| the t2mat template as shipped (texture + maps, one graph) | 35.4 s, card peak 79 GB |

The maps alone peak at ~33 GB on the card.

## Findings

- **Height and AO are the strong maps.** They are clean relief with the right polarity on stone, mud,
  scales, knit, leather and clockwork. Basecolor removes most baked lighting, but on a raking-light
  slate some shadow patches survive.
- **The normal map is the weak one.** It is good on deep relief, but nearly flat on oak, tatami,
  terrazzo, ice, fur and, worst, hand-painted stylised stone, whose height map is fine. For stylised
  art, derive the normals from the height map.
- **Albedo leaks into height** where there is little real relief: fur spots and the white ice
  fractures read as raised.
- **Seamless tiling works.** The wrap-edge step is ≈0.7–1.1× the typical neighbouring-pixel step with
  tiling on. With tiling off it is 3× for normal and **24×** for height on the sandstone. Tiling cannot
  make a non-tiling photo tile, because the maps follow the content.
- **Resolution: stay at 2048².** 1024² gives softer detail. 4096² takes 7.5× as long and gives
  *flatter* normals.
- **Not a scene estimator, but it behaves like one:** a street photo comes back as a depth map with
  wall-facing normals. A real-photo height map, like the brick wall's, bulges in the middle (a
  perspective prior).
- Normal convention was checked against the height gradient: R correlates with −∂h/∂x (r 0.81) and G with
  +∂h/∂y measured downwards (r 0.74), which is OpenGL.
