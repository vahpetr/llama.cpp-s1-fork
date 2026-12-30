# libhalo serves RDNA 3.5 (gfx115x: Strix Halo gfx1151 and, by community report, gfx1152), declared
# here and nowhere else. RDNA 3 (gfx110x) is libr3d's; libr3d also compiles for ^gfx11 as fallback
# behind libhalo on gfx115x (selected in plugin load order; see root CMakeLists.txt).
# The kernels rely on wave32 and the gfx11 WMMA fragment layouts (the wave32 A/B fragment is the whole
# 16-wide k run; see halo_wmma.h); built for other generations they would compute garbage.
# RAD_GPU_TARGETS must name the card: a code object is picked by exact target, and gfx11-generic
# (libr3d's) does not build libhalo.
#
# A build targeting other cards skips libhalo. The engine then has no device kernel library for that
# card and refuses ops only a reference library implements, unless
# --debug-accept-reference-kernels is passed (spec §17). The supported fix is a kernel library for
# that card.
#
# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S libhalo -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`, naming the HIP compiler as for
# the tree); see cmake/RadAddPlugin.cmake.
#
# Declaration (schemas, rows, layouts) is shared with libr4d by design -- see libhalo/README.md.
# Kernel units live in HALO_UNITS; every row in halo_rows.cpp is backed by a strong definition.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libhalo LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(HALO_GPU_TARGETS "^gfx115")
if(NOT HALO_GPU_TARGETS)
  message(STATUS
    "libhalo: RDNA 3.5 (gfx115x) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

# Kernel units (each "unit|extra flags", mirroring libr4d's R4D_UNITS). Every unit compiles
# -ffp-contract=off (rad_hipify): the quantised all-reduce requires it, for the reason
# libr4d/CMakeLists.txt gives.
set(HALO_UNITS
  "halo_ar_entry|"
  "halo_ar_gather_2rank|"
  "halo_ar_gather_Nrank|"
  "halo_ar_ln_had_quant_i8|"
  "halo_ar_oneshot_2rank_exact|"
  "halo_ar_oneshot_2rank_wht6|"
  "halo_ar_oneshot_Nrank_exact|"
  "halo_ar_twoshot_Nrank_exact|"
  "halo_ar_twoshot_Nrank_ti8|"
  "halo_attn_dense_bf16|"
  "halo_attn_embed_bf16|"
  "halo_attn_gen|"
  "halo_attn_mqa_sparse_h256|"
  "halo_attn_paged_gqa8|"
  "halo_attn_paged_h128_gqa1|"
  "halo_attn_paged_h128_gqa16|"
  "halo_attn_paged_h128_gqa2|"
  "halo_attn_paged_h128_gqa2w|"
  "halo_attn_paged_h128_gqa4|"
  "halo_attn_paged_h128_gqa7|"
  "halo_attn_paged_h128_gqa8w|"
  "halo_attn_paged_h256_gqa12|"
  "halo_attn_paged_h256_gqa2|"
  "halo_attn_paged_h256_gqa4|"
  "halo_attn_paged_h256_gqa6|"
  "halo_attn_paged_h256_gqa6_bs4|"
  "halo_attn_paged_h256_gqa8_bs4|"
  "halo_attn_paged_window|"
  "halo_attn_rel|"
  "halo_attn_vit_h72_bf16|"
  "halo_audio|"
  "halo_conv2d_nhwc|"
  "halo_conv_t1d|"
  "halo_dflash_conv_fused|"
  "halo_dsa|"
  "halo_ernie_dsa|"
  "halo_fused_quant_fp8|"
  "halo_gdn_chunk_scan|"
  "halo_gdn_kkt_solve|"
  "halo_gdn_recurrent_update_k128_v128_bf16_fp32state|"
  "halo_gdp|"
  "halo_gemm_bf16_nt_m16|"
  "halo_gemm_bf16_nt_m64|"
  "halo_gemm_bf16_nt_tiled|"
  "halo_gemm_fp8_f32scale|"
  "halo_gemm_fp8a16_m1|"
  "halo_gemm_fp8a8|"
  "halo_gemm_i8a8_fused|"
  "halo_gemm_iqr|"
  "halo_gemm_mxfp4a8_decode|"
  "halo_gemm_mxfp4a8_gated|"
  "halo_gemm_mxfp4a8_gemv|"
  "halo_gemm_mxfp4a8_nt_m64|"
  "halo_gemm_mxfp4a8_tiled|"
  "halo_gemm_nt_bias|"
  "halo_gemm_wa16_nt_m64|"
  "halo_gemm_wa8_nt_m64|"
  "halo_gemm_wa8_tiled|"
  "halo_gemm_wpa8i8_tiled|"
  "halo_givens_dense|"
  "halo_givens_rotate|"
  "halo_hc_bf16|"
  "halo_hc_read|"
  "halo_inkling|"
  "halo_logits_gemm|"
  "halo_logits_vocab|"
  "halo_lora_bf16|"
  "halo_mla|"
  "halo_model_bf16|"
  "halo_moe|"
  "halo_moe_gemm_bf16|"
  "halo_moe_gemm_q|"
  "halo_moe_gemv|"
  "halo_moe_iqr|"
  "halo_moe_mxfp4|"
  "halo_mtp_enter|"
  "halo_nemochonk_elem_bf16|"
  "halo_nemotron_bf16|"
  "halo_p2p_copy2d|"
  "halo_prefetch|"
  "halo_qk_norm_rope_gate|"
  "halo_qsa_score_bf16|"
  "halo_quant_act_fp8|"
  "halo_quant_pow2_e4m3|"
  "halo_rmsnorm_quant_i8|"
  "halo_router_gemm_scatter|"
  "halo_router_sigmoid_gemm|"
  "halo_sam_attn_bf16|"
  "halo_scale_rows_bf16|"
  "halo_upscaler|"
  "halo_vsa|"
)

set(HALO_SRC "")
foreach(u ${HALO_UNITS})
  string(REPLACE "|" ";" parts "${u}")
  list(GET parts 0 unit)
  list(LENGTH parts n)
  set(extra "")
  if(n GREATER 1)
    list(GET parts 1 extra)
  endif()
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "libhalo unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  if(extra)
    set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${extra}")
  endif()
  list(APPEND HALO_SRC "${src}")
endforeach()

# The host sources are declaration only: the row table, weight layouts and relayouts, operand
# descriptions and fusion claims, plus the generated stubs for units not yet ported. They are pure
# host C++ that includes neither halo.h nor hip_runtime.h, so these tables compile and can be
# inspected without ROCm.
set(HALO_DECLARATION halo_rows.cpp halo_layout.cpp halo_fp8_layout.cpp halo_iqr_layout.cpp
                     halo_shapes.cpp halo_fuse.cpp)

rad_add_plugin(libhalo kernels
  SOURCES     ${HALO_DECLARATION}
  HIP_SOURCES ${HALO_SRC}
  GPU_TARGETS ${HALO_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(libhalo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)

# rad_plugin_info's build_target is this build's own target list, spelled as the device reports its
# arch, because the loader warns when a plugin claims a card the running device is not
# (core/plugin/loader.cpp, target_covers). Same as libr3d's R3D_BUILD_TARGET.
string(REPLACE ";" " " HALO_BUILD_TARGET "${HALO_GPU_TARGETS}")
target_compile_definitions(libhalo PRIVATE HALO_BUILD_TARGET="${HALO_BUILD_TARGET}")

# Catalogue dump: r4d_selftest auto-detects libhalo (via argv[0] or plugin path / --halo).
# Avoid compiling the 41k-LOC selftest TU twice when libr4d already built r4d_selftest.
if(TARGET r4d_selftest)
  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/bin/halo_selftest
    COMMAND ${CMAKE_COMMAND} -E create_symlink r4d_selftest ${CMAKE_BINARY_DIR}/bin/halo_selftest
    DEPENDS r4d_selftest
    COMMENT "Linking halo_selftest -> r4d_selftest")
  add_custom_target(halo_selftest ALL DEPENDS ${CMAKE_BINARY_DIR}/bin/halo_selftest)
  install(PROGRAMS ${CMAKE_BINARY_DIR}/bin/halo_selftest DESTINATION ${CMAKE_INSTALL_BINDIR})
elseif(EXISTS "${CMAKE_SOURCE_DIR}/libr4d/r4d_selftest.cpp")
  add_executable(halo_selftest ${CMAKE_SOURCE_DIR}/libr4d/r4d_selftest.cpp)
  # Links the HIP runtime to allocate the device buffers it feeds the kernels.
  target_link_libraries(halo_selftest PRIVATE radiance::abi ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
  target_include_directories(halo_selftest PRIVATE ${CMAKE_SOURCE_DIR}/libr4d)
  set_target_properties(halo_selftest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  install(TARGETS halo_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# Interface parity with libr4d (halo_parity.cpp): schemas, rows, constraints, tunables and the
# concurrency/collective promises, compared table against table. Only a build that produces both
# plugins (RAD_GPU_TARGETS naming a gfx12 part and gfx1151) can run it; tests/CMakeLists.txt adds
# the test then.
if(TARGET libr4d)
  add_executable(halo_parity ${CMAKE_CURRENT_SOURCE_DIR}/halo_parity.cpp)
  target_link_libraries(halo_parity PRIVATE radiance::abi ${CMAKE_DL_LIBS})
  set_target_properties(halo_parity PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()

# C++17 for the same reason as libr4d: kernel cost figures are for C++17, and the ported units are
# written against it.
set_target_properties(libhalo PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
