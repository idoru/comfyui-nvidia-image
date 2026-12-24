#!/usr/bin/env bash
# Download model weights into the shared models volume, via `hf download`
# (hf_xet): LTX-2.5 (+ the IC-LoRAs), MiniMax-H3, ComfyUI's native Hunyuan3D, TRELLIS.2 (+Pixal3D, MoGe), YuE2,
# P-H3-Image, RelayVSR, Kandinsky 6 VSR / ImageSR 2.0, Krea-2, LongCat-Video-Avatar, SeedVR2, PiD, SAM 3D Body,
# UltraTex, TripoSplat, Ideogram 4.6, BiRefNet v2, PAN2, Direct3D-V3, Ming-Image
# Wan-Animate-2 and Comfy Tatami nodes, plus the HyperFlow H3 Flash GGUFs and pi-H3
# adapters (custom nodes).
#
# Usage:
#   scripts/fetch_models.sh [--dry-run] [--bf16] [--refresh] [--only GROUP[,GROUP...]]
#
#   --dry-run   size check and plan only, download nothing
#   --bf16      also fetch the bf16 / larger variants (~80 GB extra). The
#               official templates use the int8_convrot variants.
#   --refresh   replace files whose size differs from upstream (default: keep them)
#   --only      limit to groups: ltx25, h3, wanvae, hunyuan3d, trellis2, yue2, hyperflow, pih3, regen2k, regen2kic,
#               ph3image, h3image, relayvsr, krea2, longcat, seedvr2, pid,
#               esrgan, moge, sam3dbody, ultratex, triposplat, k6vsr, imagesr,
#               ideogram46, birefnet2, pan2, direct3d3, ming, wananimate2, tatami
#
# Settings (environment, else .env, else the default):
#   COMFY_MODELS_DIR    models directory, default ./models (relative to the repo);
#                       created if missing. MODELS_ROOT is accepted as an alias.
#   COMFY_MODELS_MOUNT  optional mountpoint the models directory must sit on, so an
#                       unmounted drive can't silently fill the root filesystem
#   RESERVE_GB          free space to leave after downloading, default 50
#
# Files land in per-release dirs (hunyuan3d/, trellis-2/, yue2/) with ComfyUI
# category subdirs, mapped in via extra_model_paths.yaml. The file list is
# taken from the Comfy-Org workflow_templates for these models.
set -euo pipefail

[[ -n "${MODELS_ROOT:-}" ]] && export COMFY_MODELS_DIR="$MODELS_ROOT"
. "$(dirname "${BASH_SOURCE[0]}")/lane.sh"
MODELS_ROOT=$COMFY_MODELS_DIR
MOUNT_POINT=${COMFY_MODELS_MOUNT:-}
RESERVE_GB=${RESERVE_GB:-50}

DRY_RUN=0
WITH_BF16=0
REFRESH=0
ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --bf16) WITH_BF16=1 ;;
    --refresh) REFRESH=1 ;;
    --only) ONLY="$2"; shift ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

# group|variant|repo|path in repo|destination dir (relative to MODELS_ROOT)
MANIFEST="
hunyuan3d|base|Comfy-Org/Hunyuan-3D-2.1|hunyuan_3d_v2.1.safetensors|hunyuan3d/checkpoints
hunyuan3d|base|Comfy-Org/Hunyuan-3D-2.0|split_files/hunyuan3d-dit-v2_fp16.safetensors|hunyuan3d/checkpoints
hunyuan3d|base|Comfy-Org/Hunyuan-3D-2.0|split_files/hunyuan3d-dit-v2-mv_fp16.safetensors|hunyuan3d/checkpoints
hunyuan3d|base|Comfy-Org/Hunyuan-3D-2.0|split_files/hunyuan3d-dit-v2-mv-turbo_fp16.safetensors|hunyuan3d/checkpoints
trellis2|base|Comfy-Org/TRELLIS.2|diffusion_models/trellis_2_int8_convrot.safetensors|trellis-2/diffusion_models
trellis2|base|Comfy-Org/TRELLIS.2|clip_vision/dino_v3_vit_l.safetensors|trellis-2/clip_vision
trellis2|base|Comfy-Org/Pixal3D|diffusion_models/pixal3d_int8_convrot.safetensors|trellis-2/diffusion_models
trellis2|base|Comfy-Org/Pixal3D|diffusion_models/pixal3d_multiview_int8_convrot.safetensors|trellis-2/diffusion_models
trellis2|base|Comfy-Org/Pixal3D|clip_vision/dino_v3_L_naf_fp32.safetensors|trellis-2/clip_vision
trellis2|base|Comfy-Org/Pixal3D|vae/trellis_2_shape_vae_bf16.safetensors|trellis-2/vae
trellis2|base|Comfy-Org/Pixal3D|vae/trellis_2_texture_vae_bf16.safetensors|trellis-2/vae
trellis2|base|Comfy-Org/MoGe|geometry_estimation/moge_2_vitl_normal_fp16.safetensors|trellis-2/geometry_estimation
trellis2|base|Comfy-Org/BiRefNet|background_removal/birefnet.safetensors|trellis-2/background_removal
trellis2|bf16|Comfy-Org/TRELLIS.2|diffusion_models/trellis_2_bf16.safetensors|trellis-2/diffusion_models
trellis2|bf16|Comfy-Org/Pixal3D|diffusion_models/pixal3d_bf16.safetensors|trellis-2/diffusion_models
trellis2|bf16|Comfy-Org/Pixal3D|diffusion_models/pixal3d_multiview_bf16.safetensors|trellis-2/diffusion_models
yue2|base|Comfy-Org/YuE2|checkpoints/yue2_3b_int8_convrot.safetensors|yue2/checkpoints
yue2|base|Comfy-Org/YuE2|audio_encoders/sheetsage2_bf16.safetensors|yue2/audio_encoders
yue2|bf16|Comfy-Org/YuE2|checkpoints/yue2_3b_bf16.safetensors|yue2/checkpoints
hyperflow|base|VideoRebirthAI/hyperflow-h3-flash|fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q8_0.gguf|hyperflow-h3-flash/diffusion_models
hyperflow|base|VideoRebirthAI/hyperflow-h3-flash|fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf|hyperflow-h3-flash/diffusion_models
hyperflow|bf16|VideoRebirthAI/hyperflow-h3-flash|ref2va_gguf/minimax_h3_ref2va_hyperflow_flash_14b-Q8_0.gguf|hyperflow-h3-flash/diffusion_models
pih3|base|Lakonik/pi-H3|pi_h3_2step_dwd_adapter_int8_convrot.safetensors|pi-h3/loras
pih3|base|Lakonik/pi-H3|pi_h3_4step_dwd_adapter_int8_convrot.safetensors|pi-h3/loras
pih3|base|Lakonik/pi-H3|pi_h3_2step_adapter/diffusion_pytorch_model.safetensors|pi-h3/loras/pi_h3_2step_adapter
pih3|base|Lakonik/pi-H3|pi_h3_4step_adapter/diffusion_pytorch_model.safetensors|pi-h3/loras/pi_h3_4step_adapter
regen2k|base|DrakenZA/Open-H3-Regenerate-2K-ComfyUI|open_h3_regenerate_2k_comfy_swiglu_fixed.safetensors|regen-2k/loras
regen2k|base|DrakenZA/Open-H3-Regenerate-2K-ComfyUI|minimax_h3_open_regenerate_2k_r128_comfyui_bf16_swiglu_fixed.safetensors|regen-2k/loras
regen2k|base|Efficient-Large-Model/Open-H3-Regenerate-2K|latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors|regen-2k/latent_upscale_models
regen2k|base|Rkss/Open-H3-Regenerate-2K-lora|minimax_h3_open_regenerate_2k_rank576_comfyui_bf16.safetensors|regen-2k/loras
regen2k|base|Rkss/Open-H3-Regenerate-2K-lora|minimax_h3_open_regenerate_2k_rank64_comfyui_bf16.safetensors|regen-2k/loras
regen2kic|base|slmonker/Open-H3-Regenerate-2K-IC-ComfyUI|minimax_h3_open_regenerate_2k_ic_comfy_bf16.safetensors|regen-2k/loras
regen2kic|base|RunningHubAI/rh-minimax-h3-hyperflow-8step-v1.0-comfyui-bf16.safetensors-lora|minimax_h3_hyperflow_8step_v1.0_comfyui_bf16.safetensors|regen-2k/loras
regen2kic|base|Efficient-Large-Model/Open-H3-Regenerate-2K-IC|lora/minimax_h3_lms_v1.0_r64.safetensors|regen-2k/loras
ph3image|base|PrunaAI/P-H3-Image-Comfy|diffusion_models/p-h3-image_int8_convrot.safetensors|p-h3-image/diffusion_models
ph3image|base|PrunaAI/P-H3-Image-Comfy|text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors|p-h3-image/text_encoders
ph3image|base|PrunaAI/P-H3-Image-Comfy|text_encoders/p-h3-image_prompt_upsampler_bf16.safetensors|p-h3-image/text_encoders
ph3image|base|PrunaAI/P-H3-Image-Comfy|vae/p-h3-image_vae_bf16.safetensors|p-h3-image/vae
ph3image|bf16|PrunaAI/P-H3-Image-Comfy|diffusion_models/p-h3-image_bf16.safetensors|p-h3-image/diffusion_models
ph3image|bf16|PrunaAI/P-H3-Image-Comfy|text_encoders/p-h3-image_text_encoder_bf16.safetensors|p-h3-image/text_encoders
relayvsr|base|Comfy-Org/RelayVSR|diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors|relayvsr/diffusion_models
relayvsr|base|Comfy-Org/RelayVSR|diffusion_models/relayvsr_x4_int8_convrot.safetensors|relayvsr/diffusion_models
relayvsr|base|Comfy-Org/RelayVSR|vae/relayvsr_flash_vae_x2_fp32.safetensors|relayvsr/vae
relayvsr|base|Comfy-Org/RelayVSR|vae/relayvsr_flash_vae_x4_fp32.safetensors|relayvsr/vae
krea2|base|Comfy-Org/Krea-2|diffusion_models/krea2_turbo_int8_convrot.safetensors|krea-2/diffusion_models
h3image|base|Comfy-Org/MiniMax-H3-Image|diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors|diffusion_models
h3image|base|Comfy-Org/MiniMax-H3-Image|text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors|text_encoders
h3image|base|Comfy-Org/MiniMax-H3-Image|text_encoders/qwen3.5_9b_w4a8_gptq.safetensors|text_encoders
h3image|base|Comfy-Org/MiniMax-H3-Image|vae/minimax_h3_image_vae_fp16.safetensors|vae
h3image|bf16|Comfy-Org/MiniMax-H3-Image|diffusion_models/minimax_h3_image_pruned_bf16.safetensors|diffusion_models
h3image|bf16|Comfy-Org/MiniMax-H3-Image|diffusion_models/minimax_h3_image_pruned_w4a8.safetensors|diffusion_models
h3image|bf16|Comfy-Org/MiniMax-H3-Image|text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors|text_encoders
longcat|base|Comfy-Org/LongCat-Video-Avatar|diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors|longcat-avatar/diffusion_models
longcat|base|Comfy-Org/LongCat-Video-Avatar|loras/longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors|longcat-avatar/loras
longcat|base|Comfy-Org/LongCat-Video-Avatar|loras/longcat-avatar-1.6_opsd_lora_rank128_bf16.safetensors|longcat-avatar/loras
longcat|base|Comfy-Org/LongCat-Video-Avatar|audio_encoders/whisper_large_v3_encoder_fp16.safetensors|longcat-avatar/audio_encoders
longcat|base|Comfy-Org/LongCat-Video-Avatar|text_encoders/umt5_xxl_int8_convrot.safetensors|longcat-avatar/text_encoders
longcat|bf16|Comfy-Org/LongCat-Video-Avatar|text_encoders/umt5_xxl_fp16.safetensors|longcat-avatar/text_encoders
seedvr2|base|Comfy-Org/SeedVR2|diffusion_models/seedvr2_3b_int8_convrot.safetensors|seedvr2/diffusion_models
seedvr2|base|Comfy-Org/SeedVR2|diffusion_models/seedvr2_7b_int8_convrot.safetensors|seedvr2/diffusion_models
seedvr2|base|Comfy-Org/SeedVR2|diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors|seedvr2/diffusion_models
seedvr2|base|Comfy-Org/SeedVR2|vae/seedvr2_ema_vae_fp16.safetensors|seedvr2/vae
pid|base|Comfy-Org/PixelDiT|diffusion_models/pid_1.5_flux1_1024_to_4096_4step_int8_convrot.safetensors|pid/diffusion_models
pid|base|Comfy-Org/PixelDiT|diffusion_models/pid_1.5_flux1_1024_to_4096_int8_convrot.safetensors|pid/diffusion_models
pid|base|Comfy-Org/PixelDiT|diffusion_models/pid_1.5_flux2_1024_to_4096_4step_int8_convrot.safetensors|pid/diffusion_models
pid|base|Comfy-Org/PixelDiT|diffusion_models/pid_1.5_flux2_1024_to_4096_int8_convrot.safetensors|pid/diffusion_models
pid|base|Comfy-Org/PixelDiT|diffusion_models/pid_1.5_qwenimage_1024_to_4096_4step_int8_convrot.safetensors|pid/diffusion_models
pid|base|Comfy-Org/PixelDiT|diffusion_models/pid_1.5_qwenimage_1024_to_4096_int8_convrot.safetensors|pid/diffusion_models
pid|base|Comfy-Org/PixelDiT|text_encoders/gemma_2_2b_it_elm_fp8_scaled.safetensors|pid/text_encoders
esrgan|base|Comfy-Org/Real-ESRGAN|RealESRGAN_x4plus.safetensors|upscale_models
moge|base|Comfy-Org/MoGe|geometry_estimation/moge_3_vitg_fp16.safetensors|trellis-2/geometry_estimation
moge|base|Comfy-Org/MoGe|geometry_estimation/moge_3_vitl_fp16.safetensors|trellis-2/geometry_estimation
sam3dbody|base|Comfy-Org/sam-3d-body|detection/sam_3d_body_dinov3_bf16.safetensors|sam-3d-body/detection
sam3dbody|base|Comfy-Org/sam-3d-body|detection/sam_3d_body_dinov3_int8_convrot.safetensors|sam-3d-body/detection
sam3dbody|base|Comfy-Org/sam3.1|checkpoints/sam3.1_multiplex_fp16.safetensors|sam-3d-body/checkpoints
sam3dbody|base|Comfy-Org/RT-DETR|diffusion_models/rt_detr_v4-x-hgnet_fp32.safetensors|sam-3d-body/diffusion_models
ultratex|base|Comfy-Org/UltraTex|diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors|ultratex/diffusion_models
ultratex|base|Comfy-Org/UltraTex|embeddings/flux-2-klein-9b_empty_prompt.safetensors|ultratex/embeddings
ultratex|base|Comfy-Org/UltraTex|loras/flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors|ultratex/loras
ultratex|base|Comfy-Org/UltraTex|loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors|ultratex/loras
ultratex|base|Comfy-Org/UltraTex|loras/ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors|ultratex/loras
ultratex|base|Comfy-Org/UltraTex|vae/ultratex_flux2_vae_fp32.safetensors|ultratex/vae
triposplat|base|VAST-AI/TripoSplat|diffusion_models/triposplat_fp16.safetensors|triposplat/diffusion_models
triposplat|base|VAST-AI/TripoSplat|vae/triposplat_vae_decoder_fp16.safetensors|triposplat/vae
triposplat|base|VAST-AI/TripoSplat|vae/triposplat_vae_encoder_fp16.safetensors|triposplat/vae
triposplat|base|VAST-AI/TripoSplat|clip_vision/dino_v3_vit_h.safetensors|triposplat/clip_vision
k6vsr|base|kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers|transformer/diffusion_pytorch_model.safetensors|kandinsky6-sr/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/transformer
k6vsr|base|kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers|transformer/config.json|kandinsky6-sr/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/transformer
k6vsr|base|kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers|vae/diffusion_pytorch_model.safetensors|kandinsky6-sr/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/vae
k6vsr|base|kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers|vae/config.json|kandinsky6-sr/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/vae
k6vsr|base|kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers|latent_upscaler/diffusion_pytorch_model.safetensors|kandinsky6-sr/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/latent_upscaler
k6vsr|base|kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers|latent_upscaler/config.json|kandinsky6-sr/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/latent_upscaler
k6vsr|base|kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers|model_index.json|kandinsky6-sr/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers
k6vsr|base|kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers|scheduler/scheduler_config.json|kandinsky6-sr/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/scheduler
imagesr|base|kandinskylab/Kandinsky-ImageSR-2.0|transformer/diffusion_pytorch_model.safetensors|kandinsky-imagesr/Kandinsky-ImageSR-2.0/transformer
imagesr|base|kandinskylab/Kandinsky-ImageSR-2.0|transformer/config.json|kandinsky-imagesr/Kandinsky-ImageSR-2.0/transformer
imagesr|base|kandinskylab/Kandinsky-ImageSR-2.0|vae/diffusion_pytorch_model.safetensors|kandinsky-imagesr/Kandinsky-ImageSR-2.0/vae
imagesr|base|kandinskylab/Kandinsky-ImageSR-2.0|vae/config.json|kandinsky-imagesr/Kandinsky-ImageSR-2.0/vae
imagesr|base|kandinskylab/Kandinsky-ImageSR-2.0|model_index.json|kandinsky-imagesr/Kandinsky-ImageSR-2.0
ideogram46|base|ideogram-ai/Ideogram-4.6-dev-Comfy|diffusion_models/ideogram_4.6_int8_convrot.safetensors|ideogram-4.6/diffusion_models
ideogram46|base|ideogram-ai/Ideogram-4.6-dev-Comfy|loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors|ideogram-4.6/loras
ideogram46|base|ideogram-ai/Ideogram-4.6-dev-Comfy|text_encoders/qwen3vl_8b_int8_convrot.safetensors|text_encoders
ideogram46|base|ideogram-ai/Ideogram-4.6-dev-Comfy|vae/flux2-vae.safetensors|vae
ideogram46|bf16|ideogram-ai/Ideogram-4.6-dev-Comfy|diffusion_models/ideogram_4.6_bf16.safetensors|ideogram-4.6/diffusion_models
birefnet2|base|Comfy-Org/BiRefNet-v2|background_removal/birefnet_v2_dis5k_bf16.safetensors|birefnet-v2/background_removal
birefnet2|base|Comfy-Org/BiRefNet-v2|background_removal/birefnet_v2_lite_dis5k_bf16.safetensors|birefnet-v2/background_removal
birefnet2|base|Comfy-Org/BiRefNet-v2|background_removal/birefnet_v2_hrsod_bf16.safetensors|birefnet-v2/background_removal
birefnet2|base|Comfy-Org/BiRefNet-v2|background_removal/birefnet_v2_cod_bf16.safetensors|birefnet-v2/background_removal
pan2|base|Comfy-Org/PAN2|diffusion_models/pan2_int8_convrot.safetensors|pan2/diffusion_models
pan2|base|Comfy-Org/PAN2|diffusion_models/fastpan2_int8_convrot.safetensors|pan2/diffusion_models
pan2|base|Comfy-Org/PAN2|text_encoders/qwen3.5_9b_int8_convrot.safetensors|pan2/text_encoders
pan2|base|Comfy-Org/PAN2|vae/wan2.2_vae.safetensors|vae
pan2|bf16|Comfy-Org/PAN2|diffusion_models/pan2_bf16.safetensors|pan2/diffusion_models
direct3d3|base|Comfy-Org/Direct3D-v3|diffusion_models/direct3d_v3_512_int8_convrot.safetensors|direct3d-v3/diffusion_models
direct3d3|base|Comfy-Org/Direct3D-v3|diffusion_models/direct3d_v3_1024_int8_convrot.safetensors|direct3d-v3/diffusion_models
direct3d3|base|Comfy-Org/Direct3D-v3|diffusion_models/direct3d_v3_1536_int8_convrot.safetensors|direct3d-v3/diffusion_models
direct3d3|base|Comfy-Org/Direct3D-v3|clip_vision/dino_v3_vit_h_bf16.safetensors|clip_vision
direct3d3|bf16|Comfy-Org/Direct3D-v3|diffusion_models/direct3d_v3_1536_fp16.safetensors|direct3d-v3/diffusion_models
ming|base|Comfy-Org/Ming-Image|diffusion_models/ming_image_0.1_design_int8_convrot.safetensors|ming-image/diffusion_models
ming|base|Comfy-Org/Ming-Image|diffusion_models/ming_image_0.1_design_layer_int8_convrot.safetensors|ming-image/diffusion_models
ming|base|Comfy-Org/Ming-Image|diffusion_models/ming_image_0.2_design_int8_convrot.safetensors|ming-image/diffusion_models
ming|base|Comfy-Org/Ming-Image|diffusion_models/ming_image_0.2_design_layer_int8_convrot.safetensors|ming-image/diffusion_models
ming|base|Comfy-Org/Ming-Image|text_encoders/ming_image_0.1_ling_mini_2.0_int8_convrot.safetensors|ming-image/text_encoders
ming|base|Comfy-Org/Ming-Image|text_encoders/ming_image_0.1_ling_mini_2.0_layer_int8_convrot.safetensors|ming-image/text_encoders
ming|base|Comfy-Org/Ming-Image|text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors|ming-image/text_encoders
ming|base|Comfy-Org/Ming-Image|text_encoders/ming_image_0.2_ling_mini_2.0_layer_int8_convrot.safetensors|ming-image/text_encoders
ming|base|Comfy-Org/Ming-Image|vae/ming_image_vae_bf16.safetensors|ming-image/vae
wananimate2|base|Comfy-Org/Wan-Animate-2|diffusion_models/wan_animate_2_int8_convrot.safetensors|wan-animate-2/diffusion_models
wananimate2|base|Comfy-Org/Wan-Animate-2|diffusion_models/wan_animate_2_distill_int8_convrot.safetensors|wan-animate-2/diffusion_models
wananimate2|base|Comfy-Org/Wan-Animate-2|loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors|wan-animate-2/loras
wananimate2|base|Comfy-Org/Wan-Animate-2|clip_vision/clip_vision_h.safetensors|wan-animate-2/clip_vision
wananimate2|base|Comfy-Org/Wan-Animate-2|vae/Wan2_1_VAE_bf16.safetensors|wan-animate-2/vae
wananimate2|base|Comfy-Org/Wan-Animate-2|text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors|text_encoders
tatami|base|Comfy-Org/Comfy-Tatami|diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors|tatami/diffusion_models
tatami|base|Comfy-Org/Comfy-Tatami|loras/comfy_tatami_basecolor.safetensors|tatami/loras
tatami|base|Comfy-Org/Comfy-Tatami|loras/comfy_tatami_normal.safetensors|tatami/loras
tatami|base|Comfy-Org/Comfy-Tatami|loras/comfy_tatami_height.safetensors|tatami/loras
tatami|base|Comfy-Org/Comfy-Tatami|loras/comfy_tatami_roughness.safetensors|tatami/loras
tatami|base|Comfy-Org/Comfy-Tatami|loras/comfy_tatami_ao.safetensors|tatami/loras
tatami|base|Comfy-Org/Comfy-Tatami|embeddings/marigold_v2_albedo_conditioning.safetensors|tatami/embeddings
tatami|base|Comfy-Org/Comfy-Tatami|embeddings/marigold_v2_depth_conditioning.safetensors|tatami/embeddings
tatami|base|Comfy-Org/Comfy-Tatami|embeddings/marigold_v2_normals_conditioning.safetensors|tatami/embeddings
tatami|base|Comfy-Org/Comfy-Tatami|vae/marigold_v2_albedo_vae.safetensors|tatami/vae
tatami|base|Comfy-Org/Comfy-Tatami|vae/marigold_v2_depth_log_stage2_vae.safetensors|tatami/vae
tatami|base|Comfy-Org/Comfy-Tatami|vae/marigold_v2_normals_vae.safetensors|tatami/vae
ltx25|base|Lightricks/LTX-2.5|diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors|ltx-2.5/diffusion_models
ltx25|base|Lightricks/LTX-2.5|text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors|ltx-2.5/text_encoders
ltx25|base|Lightricks/LTX-2.5|vae/ltx-2.5-video-vae-bf16.safetensors|ltx-2.5/vae
ltx25|base|Lightricks/LTX-2.5|vae/ltx-2.5-audio-vae-bf16.safetensors|ltx-2.5/vae
ltx25|base|Lightricks/LTX-2.3|ltx-2.3-spatial-upscaler-x2-1.1.safetensors|ltx-2.3
ltx25|base|Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control|ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors|loras
ltx25|base|Lightricks/LTX-2.3-22b-IC-LoRA-Motion-Track-Control|ltx-2.3-22b-ic-lora-motion-track-control-ref0.5.safetensors|loras
ltx25|base|Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting|ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors|loras
ltx25|base|Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients|ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors|loras
ltx25|base|Lightricks/LTX-2.3-22b-IC-LoRA-Instant-Shave|ltx-2.3-22b-ic-lora-instant-shave-0.9.safetensors|loras
ltx25|base|depth-anything/Video-Depth-Anything-Small|video_depth_anything_vits.pth|videodepthanything
h3|base|Comfy-Org/MiniMax-H3|diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors|diffusion_models
h3|base|Comfy-Org/MiniMax-H3|diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors|diffusion_models
h3|base|Comfy-Org/MiniMax-H3|vae/minimax_h3_video_vae_fp16.safetensors|vae
h3|base|Comfy-Org/MiniMax-H3|vae/minimax_h3_audio_vae_fp32.safetensors|vae
wanvae|base|Comfy-Org/Wan_2.1_ComfyUI_repackaged|split_files/vae/wan_2.1_vae.safetensors|vae
"

human() { numfmt --to=iec-i --suffix=B "$1"; }

# Size from the Hub's resolve endpoint (X-Linked-Size on the redirect).
# Small non-LFS files (bundle JSON configs) have no X-Linked-Size; fall back to
# the Content-Length of the final response.
# Gated repos (Ideogram) need the token the hf CLI is logged in with.
HF_TOKEN=${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token" 2>/dev/null || true)}
remote_size() {
  local h s auth=()
  [[ -n "$HF_TOKEN" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  h=$(curl -fsSIL "${auth[@]}" "https://huggingface.co/$1/resolve/main/$2" | tr -d '\r')
  s=$(awk -F': ' 'tolower($1)=="x-linked-size" {print $2; exit}' <<< "$h")
  [[ -n "$s" ]] || s=$(awk -F': ' 'tolower($1)=="content-length" {v=$2} END {print v}' <<< "$h")
  echo "$s"
}

# --- preflight -----------------------------------------------------------
command -v hf >/dev/null || { echo "hf CLI not found" >&2; exit 1; }
if [[ -n "$MOUNT_POINT" ]] && ! mountpoint -q "$MOUNT_POINT"; then
  echo "ERROR: $MOUNT_POINT is not a mountpoint; refusing to download onto the root filesystem." >&2
  exit 1
fi
mkdir -p "$MODELS_ROOT"
echo "Models dir:  $MODELS_ROOT"

# --- plan ----------------------------------------------------------------
declare -a TODO=()
need=0
printf '%-10s %-55s %10s  %s\n' GROUP FILE SIZE STATUS
while IFS='|' read -r group variant repo path dest; do
  [[ -z "$group" ]] && continue
  [[ "$variant" == bf16 && $WITH_BF16 -eq 0 ]] && continue
  [[ -n "$ONLY" && ",$ONLY," != *",$group,"* ]] && continue
  size=$(remote_size "$repo" "$path")
  [[ -n "$size" ]] || { echo "ERROR: could not resolve size of $repo/$path" >&2; exit 1; }
  target="$MODELS_ROOT/$dest/$(basename "$path")"
  if [[ -f "$target" && $(stat -c %s "$target") -eq $size ]]; then
    status=present
  elif [[ -f "$target" && $REFRESH == 0 ]]; then
    status="present (differs from upstream; --refresh replaces it)"
  else
    status=download
    need=$((need + size))
    TODO+=("$repo|$path|$dest")
  fi
  printf '%-10s %-55s %10s  %s\n' "$group" "$(basename "$path")" "$(human "$size")" "$status"
done <<< "$MANIFEST"

avail=$(( $(df --output=avail -B1 "$MODELS_ROOT" | tail -1) ))
reserve=$(( RESERVE_GB * 1024 * 1024 * 1024 ))
echo
echo "To download: $(human "$need") (${#TODO[@]} files)"
echo "Available:   $(human "$avail") on $(df --output=source "$MODELS_ROOT" | tail -1)"
echo "Reserve:     $(human "$reserve")"
if (( need + reserve > avail )); then
  echo "ERROR: not enough space: need $(human $((need + reserve))) including reserve." >&2
  exit 1
fi
echo "Space check OK: $(human $((avail - need))) free after download."

if (( DRY_RUN )); then echo "(dry run, nothing downloaded)"; exit 0; fi
(( ${#TODO[@]} )) || { echo "Nothing to do."; exit 0; }

# --- download ------------------------------------------------------------
# Download into a staging dir on the same filesystem (hf keeps resume metadata
# there), then mv into place, so an interrupted run never leaves a partial
# file where ComfyUI would load it.
export HF_XET_HIGH_PERFORMANCE=1
STAGING="$MODELS_ROOT/.hf-staging"
for item in "${TODO[@]}"; do
  IFS='|' read -r repo path dest <<< "$item"
  echo "==> $repo/$path -> $dest/"
  hf download "$repo" "$path" --local-dir "$STAGING/$repo"
  mkdir -p "$MODELS_ROOT/$dest"
  mv -f "$STAGING/$repo/$path" "$MODELS_ROOT/$dest/"
done
rm -rf "$STAGING"
echo "Done."
