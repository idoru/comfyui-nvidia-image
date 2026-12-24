#!/usr/bin/env python3
"""API-format builders for ComfyUI's native 3D pipelines (ComfyUI 0.45.0).

Each builder mirrors the official template of the same name (wiring and the
non-default values), written out by hand because the generic flattener in
../lib/flatten.py mis-maps several of these newer nodes' widgets (nested
dynamic combos, Save3DAdvanced's viewport state). Every input a builder does
not set is filled from the server's /object_info defaults by `finalize`, so
each graph only states what the template changes.

  hunyuan3d        image -> untextured mesh        (Hunyuan3D 2.0 / 2.1)
  hunyuan3d_mv     2-4 views -> untextured mesh    (Hunyuan3D 2.0 MV / MV turbo)
  pixal3d          image -> PBR-textured, remeshed, decimated, UV-unwrapped GLB
                   (TRELLIS.2 pipeline with the Pixal3D or TRELLIS.2 structure model)
  pixal3d_mv       4 views -> same, Pixal3D multiview
  splat            image -> gaussian splat (.spz) + turntable video + splat-to-mesh GLB
                   (TripoSplat, or its Idol fine-tune)
  moge_mesh        image / equirect panorama -> textured scene mesh (MoGe-2)
  sam3d_body       video -> rigged, animated body GLB (127-bone armature, face morphs)
                   + mesh-overlay video (SAM 3.1 tracking, RT-DETR, MoGe FOV)
  ultratex         re-texture a pixal3d mesh from a reference image with UltraTex
                   (FLUX.2 Klein base 9B + UltraTex LoRAs): albedo + metallic/roughness
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "lib"))
from graph import G, L, finalize  # noqa: E402,F401


# --------------------------------------------------------------------------- Hunyuan3D
def hunyuan3d(image, ckpt="hunyuan_3d_v2.1.safetensors", steps=30, cfg=5.0, resolution=4096,
              octree=256, seed=0, prefix="3d/hunyuan3d"):
    g = G()
    ck = g.add("ImageOnlyCheckpointLoader", ckpt_name=ckpt)
    img = g.add("LoadImage", image=image)
    m = g.add("ModelSamplingAuraFlow", model=L(ck, 0), shift=1.0, sampling="flow")
    cv = g.add("CLIPVisionEncode", clip_vision=L(ck, 1), image=L(img), crop="center")
    c = g.add("Hunyuan3Dv2Conditioning", clip_vision_output=L(cv))
    lat = g.add("EmptyLatentHunyuan3Dv2", resolution=resolution, batch_size=1)
    s = g.add("KSampler", model=L(m), positive=L(c, 0), negative=L(c, 1), latent_image=L(lat), seed=seed,
              steps=steps, cfg=cfg, sampler_name="euler", scheduler="normal", denoise=1.0)
    v = g.add("VAEDecodeHunyuan3D", samples=L(s), vae=L(ck, 2), num_chunks=8000, octree_resolution=octree)
    mesh = g.add("VoxelToMesh", voxel=L(v), algorithm="surface net", threshold=0.6)
    mesh = g.add("MeshSmoothNormals", mesh=L(mesh), crease_angle=180.0)  # raw surface has no normals
    g.add("SaveGLB", mesh=L(mesh), filename_prefix=prefix)
    return finalize(g)


def hunyuan3d_mv(views, turbo=False, seed=0, prefix="3d/hunyuan3d_mv"):
    """views: {front, left, back, right} -> filename (any subset, front required)."""
    g = G()
    ck = g.add("ImageOnlyCheckpointLoader",
               ckpt_name="hunyuan3d-dit-v2-mv-turbo_fp16.safetensors" if turbo
               else "hunyuan3d-dit-v2-mv_fp16.safetensors")
    m = g.add("ModelSamplingAuraFlow", model=L(ck, 0), shift=1.0, sampling="flow")
    enc = {}
    for side, fn in views.items():
        img = g.add("LoadImage", image=fn)
        enc[side] = L(g.add("CLIPVisionEncode", clip_vision=L(ck, 1), image=L(img), crop="none"))
    c = g.add("Hunyuan3Dv2ConditioningMultiView", **enc)
    pos = L(c, 0)
    if turbo:
        pos = L(g.add("FluxGuidance", conditioning=pos, guidance=3.5))
    lat = g.add("EmptyLatentHunyuan3Dv2", resolution=3072 if turbo else 4096, batch_size=1)
    s = g.add("KSampler", model=L(m), positive=pos, negative=L(c, 1), latent_image=L(lat), seed=seed,
              steps=20 if turbo else 30, cfg=4.0 if turbo else 5.0, sampler_name="euler", scheduler="normal",
              denoise=1.0)
    v = g.add("VAEDecodeHunyuan3D", samples=L(s), vae=L(ck, 2), num_chunks=8000, octree_resolution=256)
    mesh = g.add("VoxelToMesh", voxel=L(v), algorithm="surface net", threshold=0.6)
    mesh = g.add("MeshSmoothNormals", mesh=L(mesh), crease_angle=180.0)  # raw surface has no normals
    g.add("SaveGLB", mesh=L(mesh), filename_prefix=prefix)
    return finalize(g)


# --------------------------------------------------------------------------- TRELLIS.2 / Pixal3D
def _trellis_backend(g, model, pos, neg, faces=700000, tex=4096, upsample=1536, prefix="3d/pixal3d",
                     seeds=(56, 42, 42, 43), want_mesh=False):
    """Structure -> shape -> upsample -> texture -> remesh/decimate/unwrap/bake. Returns ids."""
    shape_vae = g.add("VAELoader", vae_name="trellis_2_shape_vae_bf16.safetensors")
    tex_vae = g.add("VAELoader", vae_name="trellis_2_texture_vae_bf16.safetensors")
    m_struct = g.add("ModelSamplingSD3", model=L(g.add("RescaleCFG", multiplier=0.7, model=L(
        g.add("CFGOverride", model=L(model), cfg=1.0, start_percent=0.667, end_percent=1.0)))), shift=5.0)
    m_shape = g.add("RescaleCFG", multiplier=0.5, model=L(
        g.add("CFGOverride", model=L(model), cfg=1.0, start_percent=0.769, end_percent=1.0)))
    s1 = g.add("KSampler", model=L(m_struct), positive=pos, negative=neg,
               latent_image=L(g.add("EmptyTrellis2LatentStructure", batch_size=1)), seed=seeds[0], steps=12,
               cfg=7.5, sampler_name="euler", scheduler="normal", denoise=1.0)
    vox = g.add("VaeDecodeStructureTrellis2", samples=L(s1), vae=L(shape_vae), resolution="32")
    st = g.add("Trellis2ShapeStage", positive=pos, negative=neg, voxel=L(vox))
    s2 = g.add("KSampler", model=L(m_shape), positive=L(st, 0), negative=L(st, 1), latent_image=L(st, 2),
               seed=seeds[1], steps=20, cfg=7.5, sampler_name="euler", scheduler="normal", denoise=1.0)
    up = g.add("Trellis2UpsampleStage", positive=L(st, 0), negative=L(st, 1), shape_latent=L(s2),
               vae=L(shape_vae), target_resolution=upsample)
    s3 = g.add("KSampler", model=L(m_shape), positive=L(up, 0), negative=L(up, 1), latent_image=L(up, 2),
               seed=seeds[2], steps=12, cfg=7.5, sampler_name="euler", scheduler="simple", denoise=1.0)
    shape = g.add("VaeDecodeShapeTrellis", samples=L(s3), vae=L(shape_vae))
    ts = g.add("Trellis2TextureStage", positive=L(up, 0), negative=L(up, 1), shape_latent=L(s3))
    s4 = g.add("KSampler", model=L(model), positive=L(ts, 0), negative=L(ts, 1), latent_image=L(ts, 2),
               seed=seeds[3], steps=12, cfg=1.0, sampler_name="euler", scheduler="normal", denoise=1.0)
    colors = g.add("VaeDecodeTextureTrellis", samples=L(s4), vae=L(tex_vae), shape_subdivides=L(shape, 1))
    # mesh post-processing: the "poly optimizing" chain
    remesh = g.add("RemeshMesh", mesh=L(shape, 0), resolution=768, sign_mode="solid",
                   **{"sign_mode.fill": 20, "sign_mode.qef": False}, band=1.0, project_back=0.0,
                   fix_poles=False, smooth_iters=20, drop_small_components=0.01, precluster_max_verts=20000000)
    dec = g.add("DecimateMesh", mesh=L(remesh), target_face_count=faces, placement_mode="midpoint")
    smooth = g.add("MeshSmoothNormals", mesh=L(dec), crease_angle=180.0)
    uv = g.add("UnwrapMesh", mesh=L(smooth), segmenter="pec", resolution=tex, padding=1, weld_distance=0.0002)
    bake = g.add("BakeTextureFromVoxel", mesh=L(uv), voxel_colors=L(colors), texture_size=tex,
                 reference_mesh=L(shape, 0))
    nrm = g.add("BakeNormalMapFromMesh", low_poly=L(uv), high_poly=L(remesh), resolution=2048, cage_distance=0.05,
                ignore_backfaces=True)
    ao = g.add("BakeAmbientOcclusion", low_poly=L(uv), high_poly=L(remesh), resolution=1024, samples=64,
               max_distance=0.71, strength=1.0, bias=0.01)
    textured = g.add("ApplyTextureToMesh", mesh=L(uv), base_color=L(bake, 0), metallic=L(bake, 1),
                     roughness=L(bake, 2), occlusion=L(ao), normal_map=L(nrm))
    final = g.add("MeshSmoothNormals", mesh=L(textured), crease_angle=180.0)
    g.add("SaveGLB", mesh=L(final), filename_prefix=prefix)
    g.add("SaveImage", images=L(bake, 0), filename_prefix=prefix + "_basecolor")
    g.add("SaveImage", images=L(g.add("RenderUVAtlas", mesh=L(uv), resolution=1024)), filename_prefix=prefix + "_uv")
    if want_mesh:  # raw (pre-remesh) shape too, to measure what the poly-optimizing chain does
        g.add("SaveGLB", mesh=L(shape, 0), filename_prefix=prefix + "_raw")
    return {"uv_mesh": uv, "bake": bake, "remesh": remesh, "shape": shape}


def _cutout(g, image, bgm):
    mask = g.add("RemoveBackground", bg_removal_model=L(bgm), image=L(image))
    return g.add("ImageCropToMask", images=L(image), masks=L(mask), width=1024, height=1024, pad_factor=1.1,
                 grow_mask=0, background="#000000")


def pixal3d(image, structure="pixal3d", faces=700000, tex=4096, prefix="3d/pixal3d", want_mesh=False,
            return_graph=False):
    """structure: 'pixal3d' (template default: Pixal3D model + MoGe FOV) or 'trellis2'."""
    g = G()
    bgm = g.add("LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors")
    img = g.add("LoadImage", image=image)
    crop = _cutout(g, img, bgm)
    cv = g.add("CLIPVisionLoader", clip_name="dino_v3_L_naf_fp32.safetensors")
    if structure == "pixal3d":
        model = g.add("UNETLoader", unet_name="pixal3d_int8_convrot.safetensors", weight_dtype="default")
        moge = g.add("MoGeInference", moge_model=L(g.add("LoadMoGeModel", model_name="moge_2_vitl_normal_fp16.safetensors")),
                     image=L(crop), resolution_level=9, fov_x_degrees=0.0, batch_size=4, force_projection=True,
                     apply_mask=True, refine_steps=3)
        fov = g.add("MoGeGeometryToFOV", moge_geometry=L(moge), axis="horizontal", unit="degrees")
        c = g.add("Pixal3DConditioning", clip_vision_model=L(cv), image=L(crop), camera_angle_x=L(fov, 0))
    else:
        model = g.add("UNETLoader", unet_name="trellis_2_int8_convrot.safetensors", weight_dtype="default")
        c = g.add("Trellis2Conditioning", clip_vision_model=L(cv), image=L(crop))
    ids = _trellis_backend(g, model, L(c, 0), L(c, 1), faces, tex, prefix=prefix, want_mesh=want_mesh)
    ids["crop"] = crop
    return (g, ids) if return_graph else finalize(g)


def pixal3d_mv(views, faces=700000, tex=4096, prefix="3d/pixal3d_mv"):
    """views: {front, left, back, right} -> filename; each is cut out with BiRefNet."""
    g = G()
    bgm = g.add("LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors")
    cv = g.add("CLIPVisionLoader", clip_name="dino_v3_L_naf_fp32.safetensors")
    crops = {side: L(_cutout(g, g.add("LoadImage", image=fn), bgm)) for side, fn in views.items()}
    model = g.add("UNETLoader", unet_name="pixal3d_multiview_int8_convrot.safetensors", weight_dtype="default")
    c = g.add("Pixal3DMultiViewConditioning", clip_vision_model=L(cv), fov=20.0, **crops)
    _trellis_backend(g, model, L(c, 0), L(c, 1), faces, tex, prefix=prefix)
    return finalize(g)


# --------------------------------------------------------------------------- TripoSplat / Idol
SPLAT_MODELS = {
    "idol": ("idol_fp16.safetensors", "dino_v3_vit_h_bf16.safetensors", "idol_decoder_fp16.safetensors", 46),
    "triposplat": ("triposplat_fp16.safetensors", "dino_v3_vit_h.safetensors",
                   "triposplat_vae_decoder_fp16.safetensors", 46),
}


def splat(image, model="idol", num_gaussians=262144, seed=None, mesh_resolution=384, prefix=None):
    unet, clip, dec, default_seed = SPLAT_MODELS[model]
    prefix = prefix or "3d/" + model
    g = G()
    img = g.add("LoadImage", image=image)
    bgm = g.add("LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors")
    mask = g.add("RemoveBackground", bg_removal_model=L(bgm), image=L(img))
    pre = g.add("TripoSplatPreprocessImage", image=L(img), mask=L(mask), erode_radius=1, size=1024)
    m = g.add("UNETLoader", unet_name=unet, weight_dtype="default")
    vdec = g.add("VAELoader", vae_name=dec)
    c = g.add("TripoSplatConditioning", clip_vision=L(g.add("CLIPVisionLoader", clip_name=clip)),
              vae=L(g.add("VAELoader", vae_name="flux2-vae.safetensors")), image=L(pre))
    s = g.add("KSampler", model=L(m), positive=L(c, 0), negative=L(c, 1), latent_image=L(c, 2),
              seed=default_seed if seed is None else seed, steps=20, cfg=3.0, sampler_name="dpmpp_2m",
              scheduler="simple", denoise=1.0)
    sp = g.add("VAEDecodeTripoSplat", samples=L(s), vae=L(vdec), num_gaussians=num_gaussians, seed=790219963981395)
    cam = g.add("CreateCameraInfo", mode="orbit", **{"mode.yaw": 0.0, "mode.pitch": 0.0, "mode.distance": 4.005},
                target_x=0.0, target_y=0.0, target_z=0.0, roll=0.0, fov=35.0, zoom=1.0, camera_type="perspective")
    turn = g.add("RenderSplat", splat=L(sp), width=1024, height=1024, frames=75, splat_scale=1.0, sharpen=2.0,
                 headlight_shading=0.0, opacity_threshold=0.0, render_style="color", background="#848484",
                 camera_info=L(cam))
    g.add("SaveVideo", video=L(g.add("CreateVideo", images=L(turn, 0), fps=25.0)), filename_prefix=prefix + "_turntable",
          format="auto", **{"format.codec": "auto"})
    g.add("SaveGLB", mesh=L(g.add("SplatToFile3D", splat=L(sp), format="spz")), filename_prefix=prefix + "_splat")
    mesh = g.add("SplatToMesh", splat=L(sp), resolution=mesh_resolution, kernel=5, smooth=0, level=0.6,
                 min_component=500, min_opacity=0.02, color_sharpen=2.0)
    g.add("SaveGLB", mesh=L(mesh), filename_prefix=prefix + "_mesh")
    return finalize(g)


# --------------------------------------------------------------------------- MoGe
def moge_mesh(image, panorama=False, model="moge_2_vitl_normal_fp16.safetensors", decimation=1,
              prefix="3d/moge"):
    g = G()
    img = g.add("LoadImage", image=image)
    mm = g.add("LoadMoGeModel", model_name=model)
    if panorama:
        geo = g.add("MoGePanoramaInference", moge_model=L(mm), image=L(img), resolution_level=5, split_resolution=512,
                    merge_resolution=1024, batch_size=4, refine_steps=3)
    else:
        src = g.add("ImageScaleToMaxDimension", image=L(img), upscale_method="lanczos", largest_size=2048)
        geo = g.add("MoGeInference", moge_model=L(mm), image=L(src), resolution_level=9, fov_x_degrees=0.0,
                    batch_size=4, force_projection=True, apply_mask=True, refine_steps=3)
        for out in ("depth_colored", "normal_opengl"):
            g.add("SaveImage", images=L(g.add("MoGeRender", moge_geometry=L(geo), output=out)),
                  filename_prefix=prefix + "_" + out)
    mesh = g.add("MoGePointMapToMesh", moge_geometry=L(geo), batch_index=0, decimation=decimation,
                 discontinuity_threshold=0.04, texture=True)
    g.add("SaveGLB", mesh=L(mesh), filename_prefix=prefix)
    return finalize(g)


# --------------------------------------------------------------------------- SAM 3D Body
def sam3d_body(video, seconds=5.0, model="sam_3d_body_dinov3_bf16.safetensors", fmt="glb", prefix="3d/sam3d_body"):
    """fmt: 'glb' = animated, skinned body mesh (127-bone armature, face morphs); 'bvh' = mocap clip."""
    g = G()
    v = g.add("Video Slice", video=L(g.add("LoadVideo", file=video)), start_time=0.0, duration=seconds,
              strict_duration=False)
    comp = g.add("GetVideoComponents", video=L(v))
    sam3 = g.add("CheckpointLoaderSimple", ckpt_name="sam3.1_multiplex_fp16.safetensors")
    track = g.add("SAM3_VideoTrack", images=L(comp), model=L(sam3, 0),
                  conditioning=L(g.add("CLIPTextEncode", clip=L(sam3, 1), text="person")),
                  detection_threshold=0.5, max_objects=4, detect_interval=1)
    boxes = g.add("RTDETR_detect", model=L(g.add("UNETLoader", unet_name="rt_detr_v4-x-hgnet_fp32.safetensors",
                                                 weight_dtype="default")),
                  image=L(comp), threshold=0.5, class_name="person", max_detections=100)
    geo = g.add("MoGeInference", moge_model=L(g.add("LoadMoGeModel", model_name="moge_2_vitl_normal_fp16.safetensors")),
                image=L(comp), resolution_level=9, fov_x_degrees=0.0, batch_size=4, force_projection=True,
                apply_mask=True, refine_steps=3)
    fov = g.add("MoGeGeometryToFOV", moge_geometry=L(geo), axis="vertical", unit="degrees")
    body = g.add("SAM3DBody_Loader", model_file=model)
    pred = g.add("SAM3DBody_Predict", sam3d_body_model=L(body), image=L(comp), track_data=L(track), bboxes=L(boxes),
                 fov=L(fov, 0), run_hand_refinement=True, batch_size=64)
    face = g.add("SAM3DBody_FaceExpression", sam3d_body_model=L(body), mhr_pose_data=L(pred), image=L(comp),
                 strength=1.0, mouth_strength=1.0, eye_strength=2.0, brow_strength=2.0, input_threshold=0.02,
                 blendshape_smooth_window=7)
    sm = g.add("SAM3DBody_Smooth", mhr_pose_data=L(face), strength=1.0, method="gaussian", window=7,
               rotation_threshold_degrees=15.0)
    ren = g.add("SAM3DBody_Render", pose_data=L(sm), background=L(comp), width=0, height=0, render_style="mesh",
                **{"render_style.shader": "default", "render_style.opacity": 1.0,
                   "render_style.person_palette_falloff": 0.6, "render_style.region": "full_body"})
    g.add("SaveVideo", video=L(g.add("CreateVideo", images=L(ren), fps=L(comp, 2))), filename_prefix=prefix + "_overlay",
          format="auto", **{"format.codec": "auto"})
    pose_in = {"format": fmt}
    if fmt == "glb":
        pose_in.update({"format.mesh_style": "body_mesh"})
    pf = g.add("BuildPoseFile", pose_data=L(sm), sam3d_body_model=L(body), fps=L(comp, 2) if False else 24.0,
               camera_translation="off", track_index=-1, **pose_in)
    g.add("SaveGLB", mesh=L(pf), filename_prefix=prefix + ("_rig" if fmt == "glb" else "_bvh"))
    return finalize(g)


# --------------------------------------------------------------------------- UltraTex
def _ultratex_pass(g, mesh, cams, ref_img, ref_mask, lora, vae, cond, base, seed, steps, size, tex):
    model = g.add("LoraLoaderModelOnly", model=L(base), lora_name=lora, strength_model=1.0)
    nr = g.add("RenderMesh", mesh=mesh, camera_info=L(cams), mode="world normal", width=size, height=size,
               background="#ffffff")
    c = g.add("UltraTexConditioning", conditioning=L(cond), vae=L(vae), normals=L(nr, 0), masks=L(nr, 1),
              reference=ref_img, reference_mask=ref_mask, extra_views="off")
    lat = g.add("EmptyFlux2LatentImage", width=size, height=size, batch_size=6)
    s = g.add("KSampler", model=L(model), positive=L(c), negative=L(c), latent_image=L(lat), seed=seed,
              steps=steps, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    views = g.add("VAEDecode", samples=L(s), vae=L(vae))
    bake = g.add("BakeTextureFromViews", mesh=mesh, images=L(views), camera_info=L(cams), resolution=tex,
                 blend_exponent=4.0, fill_unseen=True)
    return views, bake


def ultratex(image, faces=200000, tex=4096, size=2048, steps=4, seed=1, structure="pixal3d", prefix="3d/ultratex"):
    """Generate a mesh with pixal3d() and re-texture its unwrapped mesh with UltraTex.

    Mirrors the UltraTex PR's reference graph (Comfy-Org/ComfyUI #17636) minus its
    optional refine passes: Klein base 9B int8 + distill LoRA 0.5 + UltraTex LoRA,
    the saved empty-prompt conditioning, 6 world-normal views (orbit of 4 + top
    and bottom) at `size`, 4 steps, baked at `tex` with fill-unseen. The
    metallic/roughness pass reads glTF channels (G = roughness, B = metallic).
    Both the voxel-baked (pixal3d) and the UltraTex GLB are saved.
    """
    g, ids = pixal3d(image, structure=structure, faces=faces, tex=tex, prefix=prefix + "_voxelbake",
                     return_graph=True)
    mesh = L(ids["uv_mesh"])
    unet = g.add("UNETLoader", unet_name="flux-2-klein-base-9b_int8_convrot.safetensors", weight_dtype="default")
    base = g.add("LoraLoaderModelOnly", model=L(unet), strength_model=0.5,
                 lora_name="flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors")
    cond = g.add("ConditioningLoader", conditioning_name="flux-2-klein-9b_empty_prompt.safetensors")
    vae = g.add("VAELoader", vae_name="ultratex_flux2_vae_fp32.safetensors")
    cam0 = g.add("CreateCameraInfo", mode="orbit", **{"mode.yaw": 0.0, "mode.pitch": 0.0, "mode.distance": 1.6},
                 target_x=0.0, target_y=0.0, target_z=0.0, roll=0.0, fov=35.49, zoom=1.0, camera_type="perspective")
    cams = g.add("CreateCameraOrbit", camera_info=L(cam0), count=4, yaw=360.0, pitch=0.0, poles="top and bottom")
    # reference = the same cut-out still the geometry came from, on white
    img_full = next(k for k, n in g.items() if n["class_type"] == "LoadImage")
    bgm = next(k for k, n in g.items() if n["class_type"] == "LoadBackgroundRemovalModel")
    ref_mask = g.add("RemoveBackground", bg_removal_model=L(bgm), image=L(img_full))
    alb_views, alb = _ultratex_pass(g, mesh, cams, L(img_full), L(ref_mask),
                                    "ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors", vae, cond, base,
                                    seed, steps, size, tex)
    mr_views, mr = _ultratex_pass(g, mesh, cams, L(img_full), L(ref_mask),
                                  "ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors", vae, cond,
                                  base, seed + 1, steps, size, tex)
    rough = g.add("MaskToImage", mask=L(g.add("ImageToMask", image=L(mr, 0), channel="green")))
    metal = g.add("MaskToImage", mask=L(g.add("ImageToMask", image=L(mr, 0), channel="blue")))
    out = g.add("ApplyTextureToMesh", mesh=mesh, base_color=L(alb, 0), metallic=L(metal), roughness=L(rough))
    g.add("SaveGLB", mesh=L(out), filename_prefix=prefix)
    g.add("SaveImage", images=L(alb_views), filename_prefix=prefix + "_albedo_views")
    g.add("SaveImage", images=L(mr_views), filename_prefix=prefix + "_mr_views")
    g.add("SaveImage", images=L(alb, 0), filename_prefix=prefix + "_basecolor")
    return finalize(g)


# --------------------------------------------------------------------------- Direct3D-V3
def direct3d_v3(rgb_image, cond_image, stages=(512, 1024, 1536), coarse="pixal3d", seed=2026, steps=15,
                prefix="m048/direct3d/out"):
    """Coarse mesh from Pixal3D (or TRELLIS.2) on `rgb_image`, refined by the Direct3D-V3 cascade
    conditioned on `cond_image` (a white clay render of the same view, or the RGB image itself).

    Follows the upstream PR example (direct3d_v3_refine_example.json): BiRefNet cutout of the
    conditioning image, lcm 15 steps cfg 1 with a CFGOverride of 4 over 10-90 %, then
    RemeshMesh(1536) and DecimateMesh(2 M). Saves the coarse shape, and the refined mesh after
    every stage.
    """
    g, ids = pixal3d(rgb_image, structure=coarse, prefix=prefix + "_coarse_tex", want_mesh=True,
                         return_graph=True)
    coarse_mesh = L(ids["shape"], 0)
    bgm = g.add("LoadBackgroundRemovalModel", bg_removal_name="birefnet_v2_dis5k_bf16.safetensors")
    cimg = g.add("LoadImage", image=cond_image)
    cmask = g.add("RemoveBackground", bg_removal_model=L(bgm), image=L(cimg), resolution=1024)
    cv = g.add("CLIPVisionLoader", clip_name="dino_v3_vit_h_bf16.safetensors")
    cond = g.add("Direct3DV3Conditioning", clip_vision=L(cv), resolution=str(stages[0]), mesh=coarse_mesh,
                 front_image=L(cimg), front_mask=L(cmask))
    pos, neg, lat = L(cond, 0), L(cond, 1), L(cond, 2)
    for i, res in enumerate(stages):
        if i:
            up = g.add("Direct3DV3UpsampleStage", positive=pos, samples=lat, resolution=str(res))
            pos, neg, lat = L(up, 0), L(up, 1), L(up, 2)
        unet = g.add("UNETLoader", unet_name="direct3d_v3_%d_int8_convrot.safetensors" % res, weight_dtype="default")
        m = g.add("CFGOverride", model=L(unet), cfg=4.0, start_percent=0.1, end_percent=0.9)
        lat = L(g.add("KSampler", model=L(m), positive=pos, negative=neg, latent_image=lat, seed=seed, steps=steps,
                      cfg=1.0, sampler_name="lcm", scheduler="simple", denoise=1.0))
        mesh = g.add("Direct3DV3Decode", samples=lat)
        # every stage: a 600 k-face copy for the web viewer
        g.add("SaveGLB", mesh=L(g.add("DecimateMesh", mesh=L(mesh), target_face_count=600000, placement_mode="midpoint")),
              filename_prefix="%s_d3d%d" % (prefix, res))
        if res == stages[-1]:  # the PR example's finish: remesh at 1536, decimate to 2 M faces
            final = g.add("DecimateMesh", mesh=L(g.add(
                "RemeshMesh", mesh=L(mesh), resolution=1536, sign_mode="solid",
                **{"sign_mode.fill": 20, "sign_mode.qef": False}, band=1.0, project_back=0.0, fix_poles=False,
                smooth_iters=20, drop_small_components=0.0, precluster_max_verts=20000000)),
                target_face_count=2000000, placement_mode="midpoint")
            g.add("SaveGLB", mesh=L(final), filename_prefix="%s_final2m" % prefix)
    # the coarse mesh at the same display budget
    g.add("SaveGLB", mesh=L(g.add("DecimateMesh", mesh=coarse_mesh, target_face_count=600000, placement_mode="midpoint")),
          filename_prefix="%s_coarse" % prefix)
    return finalize(g)
