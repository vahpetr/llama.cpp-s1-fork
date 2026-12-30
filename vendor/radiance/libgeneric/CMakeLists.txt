# libgeneric -- hardware-neutral GPU kernel library for kernels that are identical across
# AMD GPU architectures (gfx9 / gfx11 / gfx12). Built for every GPU target in RAD_GPU_TARGETS.
#
# Chip-specific GPU kernel libraries (libr4d, libhalo, libr3d) export rad_plugin_uses_generic() -> 1
# and libgeneric exports rad_plugin_generic() -> 1 so the loader ranks libgeneric right after the
# chip-specific GPU library and before host/reference libraries.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libgeneric LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(GEN_GPU_TARGETS "^gfx")
if("gfx11-generic" IN_LIST GEN_GPU_TARGETS)
  list(FILTER GEN_GPU_TARGETS EXCLUDE REGEX "^gfx115[0-9]$")
endif()
if(NOT GEN_GPU_TARGETS)
  message(STATUS "libgeneric: no GPU targets in RAD_GPU_TARGETS (${RAD_GPU_TARGETS}) -- not built")
  return()
endif()

set(GEN_SRC
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_dflash_markov_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_sample_ngram_f32.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_sample_chain_f32.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_sample_stages_f32.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_kv_len_trim.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_ssd.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_gdn_gated_rmsnorm_h128_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_dequant_w4_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_had_quant_act_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_had_rotate.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_rmsnorm_had_quant_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_gated_had_quant_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_gdn_gated_norm_had_quant_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_ngram_ids.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_dflash_select_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_dflash_tree_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_dflash_conv_t2_g16_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_qsa_work_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_qsa_block_key_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_quant_act_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_ple_gate_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_qsa_tail_store_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_qsa_select_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_ltx.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_gelu_mul_quant_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_encoder_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_mhc.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_kv_resolve.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_ple_conv_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_attn_res.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_lili.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_kda.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_raon_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_vit_muse.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_expert_scale_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_l2_clip_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_pair_argmax_f32.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_situ.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_gemm_f32_nt_bias.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_gemm_bf16_nt_bias.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_gdn_conv_w4_h128_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_attn_cross.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_lora_expand.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_hc.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_moe_scatter.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_moe_gather.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_qsa_score.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_moe_iqr.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_video.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_filter.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_block_sparse.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_image.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_audio.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_rowtopk_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_dsa.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_glm.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_gram_accum_fp8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_iqr_embed.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_model_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_model_kv_rope.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_nemotron_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_norm_join_bf16.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_qk_norm_rope_gate.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_qkv_norm_rope.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_rmsnorm_quant_i8.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_router.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_upscaler_cold.hip
  ${CMAKE_CURRENT_SOURCE_DIR}/gen_vision_cold.hip
)

rad_add_plugin(libgeneric kernels
  SOURCES     gen_rows.cpp gen_shapes.cpp gen_fuse.cpp gen_layout.cpp gen_hc_layout.cpp
              gen_iqr_layout.cpp
  HIP_SOURCES ${GEN_SRC}
  GPU_TARGETS ${GEN_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})

target_include_directories(libgeneric PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)

string(REPLACE ";" " " GEN_BUILD_TARGET "${GEN_GPU_TARGETS}")
target_compile_definitions(libgeneric PRIVATE GEN_BUILD_TARGET="${GEN_BUILD_TARGET}")
set_target_properties(libgeneric PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
