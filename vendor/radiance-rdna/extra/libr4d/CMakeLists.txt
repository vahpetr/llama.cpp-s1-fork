# libr4d serves RDNA4 only, declared here and nowhere else. Its kernels rely on wave32, the gfx12
# WMMA fragment layouts and gfx12-only instructions such as global_load_tr_b128; built for other
# targets they would compute garbage.
#
# A build targeting other cards skips libr4d. The engine then has no device kernel library for that
# card and refuses ops only a reference library implements, unless
# --debug-accept-reference-kernels is passed (spec §17). The supported fix is a kernel library for
# that card.
#
# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S libr4d -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`, naming the HIP compiler as for
# the tree); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libr4d LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_plugin_gpu_targets(R4D_GPU_TARGETS "^gfx12")
if(NOT R4D_GPU_TARGETS)
  message(STATUS
    "libr4d: RDNA4 (gfx12xx) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

# R4D_UNITS is the definitive list of libr4d's device translation units, as "unit|extra flags".
# The GDN chunk scan needs -mcumode. The quantised GEMMs' group sizes are source constants, not
# build options: the host packer reads r4d_args.h and the units their own defaults, which must
# agree (r4d_gemm_args.h static_asserts the w4 and w8 groups).
#
# Every unit is compiled -ffp-contract=off. The quantised all-reduce requires it: the two ranks sum
# two dequantised products per element in opposite order, and an FMA on either side makes them
# differ by ~1 ULP, breaking the replicated-state invariant. Elsewhere it keeps results and the
# costs quoted in kernel comments reproducible.

# Kernels and libr4d's declaration (row table, layouts) share one directory. There is no launch
# adapter: every entry point takes `(const RadArgs*, RadStream)` and sits beside its kernel. The
# plugin links rad_abi only, like one written out of tree.

set(R4D_UNITS
  "r4d_attn_paged_h256_gqa6|"
  "r4d_attn_paged_h128_gqa4|"
  # Gemma 4 dense sliding window: head_dim 256, 2 queries per KV head, windowed decode and
  # prefill.
  "r4d_attn_paged_h256_gqa2|"
  # Plain MHA at head_dim 256: 1 query per KV head, paged block 16 (Ling's geometry).
  # Prefill only; the decode leg keeps its MLA rows.
  "r4d_attn_paged_h256_gqa1|"
  # Gemma 3 sliding window: head_dim 128, 2 queries per KV head, windowed decode and prefill.
  "r4d_attn_paged_h128_gqa2w|"
  # A DFlash2 drafter's sliding window at head_dim 128, 8 queries per KV head (Qwen4-35B-A3B's,
  # 16 over 2), windowed decode and prefill.
  "r4d_attn_paged_h128_gqa8w|"
  # The same drafter at TP4: 4 queries per replicated KV head.
  "r4d_attn_paged_h128_gqa4w|"
  "r4d_attn_paged_h128_gqa3|"
  # One query head per KV head at 128 wide: plain MHA, the Unlimited-OCR decoder (10 over 10).
  # Both legs, prefill and decode; see the file's header for why it is not a drafter-shaped unit.
  "r4d_attn_paged_h128_gqa1|"
  # Eight queries per KV head, one body instantiated at head_dim 256 (the routed 35B-A3B) and 128
  # (MiniCPM5-2B).
  "r4d_attn_paged_gqa8|"
  # Nine queries per KV head at head_dim 128, sliding window: Laguna S 2.1's SWA layers and its
  # DFlash drafter (72 over 8, window 512); 18 warps keep the prefill block at 32 query positions.
  "r4d_attn_paged_h128_gqa9w|"
  # The gqa12, gqa4 and gqa6_bs4 units set the ratio and include the parameterised body above.
  # gqa12, head_dim 256: Qwen3.8-Flash-Next's QSA layers (24 query heads over 2).
  "r4d_attn_paged_h256_gqa12|"
  # gqa4, head_dim 256: Qwen3.5-0.8B (8 over 2).
  "r4d_attn_paged_h256_gqa4|"
  # gqa6, head_dim 256, 4-token page: the same QSA layers at four ranks, each KV head replicated
  # across a rank pair.
  "r4d_attn_paged_h256_gqa6_bs4|"
  # gqa4 and gqa8, head_dim 256, 4-token page: Qwen4-35B-A3B's QSA layers at four ranks and at
  # one or two (16 query heads over 2).
  "r4d_attn_paged_h256_gqa4_bs4|"
  "r4d_attn_paged_h256_gqa8_bs4|"
  "r4d_attn_qsa_pair_i8|"
  "r4d_attn_qsa_pair_bf16|"
  # head_dim 128/256 and 512 at 1, 2, 4 or 8 queries per KV head with any window: Gemma 4's sliding
  # (h256/gqa2, window 1024) and full (h512, gqa 8 at TP1/TP2) layers and Unlimited-OCR's h128 MHA
  # decoder. One kernel per geometry covers every q_len and reads q at any row pitch
  # (attn_paged_qrow).
  "r4d_attn_paged_window|"
  # Two queries per KV head at head_dim 128 only (Qwen3-1.7B's 16 over 8, Qwen3-ASR's decoder):
  # the gqa8 body with the ratio set.
  "r4d_attn_paged_h128_gqa2|"
  # Sixteen queries per KV head at head_dim 128 (Nemotron-H's 32 over 2 at one or two ranks).
  "r4d_attn_paged_h128_gqa16|"
  # The same ratio's sliding window at decode and verify heights: Muse Glimmer 1.5's window layers
  # (32 query heads over 2, window 2048), up to a sixteen-wave workgroup.
  "r4d_attn_paged_h128_gqa16w|"
  # Seven queries per KV head at head_dim 128: Nanbeige4.3-33B (56 over 8). Seven divides neither
  # 384 nor 64, so the unit runs 21 warps and caps a decode workgroup at 63 rows; see its header.
  "r4d_attn_paged_h128_gqa7|"
  # Six queries per KV head at head_dim 128: Nanbeige4.3-3B (48 over 8) and its DFlash2 drafter.
  "r4d_attn_paged_h128_gqa6|"
  "r4d_attn_vit_h72_bf16|"
  "r4d_attn_embed_h64_bf16|"
  # An encoder's dense attention (bidirectional, GQA in the workgroup, a two-sided window) and
  # the small ops around it: act_mul, seg_mean, qk_norm_rope with a v norm, the f32 widening.
  "r4d_attn_dense_bf16|"
  # Unlimited-OCR's SAM tower: windowed attention with decomposed relative position.
  "r4d_sam_attn_bf16|"
  "r4d_nemotron_bf16|"
  # NemoChonk-Nano's (mistrallarge5) elementwise ops: the clamped relu^2 between its expert GEMMs
  # and the wide residual's read and write ports.
  "r4d_nemochonk_elem_bf16|"
  # The image generator: attention over a paged prefix plus the pass's own rows, the causal
  # head_dim-128 dense form and the 1152-wide decoder head; plus the sampler, adaptive norm,
  # implicit-GEMM convolution and pixel ops.
  "r4d_attn_gen|"
  "r4d_conv2d_nhwc|"
  # The audio generator: a vocoder's 1-D convolutions and snake activation, the guided top-k
  # sampler for a frame's codes, the frame and window ops, and a depth decoder's short attention.
  "r4d_audio|"
  # A video latent upscaler: the 3x3x3 convolution as an implicit GEMM over voxel rows, the group
  # norm, the temporal depthwise convolution, the per-frame bilinear resize, the patch fold and the
  # re-noise.
  "r4d_upscaler|"
  # Video sparse attention: the tile selection a distilled video transformer was trained with and
  # the block-sparse attention over it.
  "r4d_vsa|"
  # Vision tower ops: layer norm, the learned-grid position embedding, and the biased GEMM with
  # activation and residual fused into its store.
  "r4d_vit_bf16|"
  # The rotary and the attention of segments of at most 8 rows in one launch (a flow head's).
  "r4d_attn_dense_rope_h64|"
  # A causal window of at most 93 keys at head_dim 64, staged in LDS, no split (Ming's vocoder).
  "r4d_attn_window_small_h64|"
  "r4d_gdn_chunk_scan_k128_v128_c64_bf16|-mcumode"
  "r4d_gdn_kkt_solve_k128_c64_bf16|"
  "r4d_gdn_recurrent_update_k128_v128_bf16_fp32state|"
  # NemoChonk's gated DeltaProduct: gdp_update (one wave a 32-row state slice) and gdp_chunk
  # (the WY block with its exact-operand products on the matrix cores).
  "r4d_gdp|"
  # The hyper-connection gated residual (in place of pre-norm plus residual add). hc_read is two
  # launches behind one entry point: the mix depends on every column of the low-rank waist, so it
  # needs a grid-wide barrier.
  "r4d_hc_bf16|"
  "r4d_hc_bf16_tiled|"
  "r4d_dsa|"
  "r4d_mla|"
  "r4d_hca|"
  "r4d_ernie_dsa|"
  # NemoChonk's sparse attention: the head_dim-256 MQA core over per-row slots (bf16 and the
  # 528-byte FP8 row) and its power-of-two E4M3 quantisers.
  "r4d_attn_mqa_sparse_h256|"
  "r4d_quant_pow2_e4m3|"
  # Mamba-2's selective state update (Nemotron-H), the KDA kernel's register layout.
  # The all-reduce kernels share one instance (peer scratch, IPC-equivalent pointers, per-block
  # flags, device sequence counters) set up by one rendezvous across ranks, so all entry points
  # live in r4d_ar_entry. Spreading them across the kernel units would give each its own copy.
  "r4d_ar_entry|"
  "r4d_ar_gather_2rank|"
  "r4d_ar_gather_Nrank|"
  "r4d_ar_oneshot_2rank_exact|"
  "r4d_ar_wres_i8g|"
  "r4d_ar_oneshot_2rank_wht6|"
  "r4d_ar_oneshot_Nrank_exact|"
  "r4d_ar_twoshot_Nrank_exact|"
  "r4d_ar_twoshot_Nrank_ti8|"
  "r4d_gemm_bf16_nt_m16|"
  "r4d_gemm_bf16_nt_m64|"
  # The same GEMM over bf16x12 weights (a bf16 weight in 12.25 bits a value, losslessly), all three
  # of its rows: gemm_bf16x12_nt_m16 forwards to _m64, and _tiled unpacks the weight for
  # r4d_gemm_bf16_nt_tiled.
  "r4d_gemm_bf16x12_nt_m64|"
  "r4d_gemm_bf16_nt_tiled|"
  "r4d_gemm_wa16_nt_m64|"
  "r4d_gemm_wpa8i8_tiled|"
  "r4d_gemm_w2a8_nt|"
  "r4d_gemm_wa8_nt_m64|"
  "r4d_gemm_wa8_tiled|"
  "r4d_gemm_w4a8_prefill|"
  "r4d_gemm_mxfp4a8_nt_m64|"
  "r4d_gemm_mxfp4a8_tiled|"
  "r4d_gemm_mxfp4a8_decode|"
  "r4d_gemm_mxfp4a8_gemv|"
  # The int8 fragment-order GEMMs and the 8-bit lm_head. The scale group is fixed at 128 (256 at
  # IQ8R), and the entry points reject a mismatch.
  "r4d_logits_gemm_i8|"
  "r4d_gemm_fp8a8|"
  "r4d_gemm_i8a8|"
  "r4d_gemm_iqr|"
  "r4d_gemm_iqr_p1|"
  "r4d_gemm_iqr_p2|"
  "r4d_gemm_iqr_p3|"
  "r4d_moe_iqr|"
  "r4d_moe_mxfp4|"
  "r4d_logits_vocab|"
  "r4d_quant_act_fp8|"
  "r4d_had_rotate|"
  "r4d_fused_quant|"
  "r4d_dflash_conv_fused|"
  "r4d_gram_accum|"
  "r4d_qsa_score_bf16|"
  "r4d_qsa_score_h16_bf16|"
  "r4d_qsa_work_bkey_tail_bf16|"
  "r4d_model_bf16|"
  # The windowed no-repeat-ngram ban: one block a row over the row's history.
  "r4d_rmsnorm_quant_i8|"
  "r4d_ar_mhc_pcn|"
  # A batch's context lengths less a runtime trim (the 31B's per-slice prefill attention).
  # A weight read into the on-die cache beside a collective (the prefetch op).
  "r4d_prefetch|"
  "r4d_ar_ln_had_quant_i8|"
  "r4d_qk_norm_rope_gate|"
  # The vocab-sharded draft head's cross-rank top-1, one id a row.
  # LiLiCorr's correlator: candidates, lattice attention, factor input, walk.
  # Inkling 2's attention (attn_paged_rel): the relative-position bias and the row sinks at head_dim
  # 128, any gqa, a plain kernel for every band.
  "r4d_attn_rel|"
  # Runtime LoRA's two halves (lora_shrink, lora_expand), per-row adapter slot: scalar and tiled rows.
  "r4d_lora_bf16|"
  # Routed MoE: router, scatter, the grouped expert GEMM and gather, in one unit because
  # the other three only feed the GEMM.
  "r4d_moe|"
  "r4d_router_sigmoid|"
  # Inkling 2 loop controller and plane-copy fusions (device-only).
  "r4d_inkling|"
  # The GEMMs over llama.cpp's native blocks (GGUF imports): gemm_nt_ggml, moe_gemm_ggml,
  # logits_gemm_ggml and embed_lookup_ggml, split across kernel families for parallel builds.
  "r4d_ds41_ggml|"
  "r4d_ds41_ggml_gemv|"
  "r4d_ds41_ggml_gemv_iq|"
  "r4d_ds41_ggml_md|"
  "r4d_ds41_ggml_md_iq1s|"
  "r4d_ds41_ggml_md_iq1s_xm|"
  "r4d_ds41_ggml_md_iq1s_xm2|"
  "r4d_ds41_ggml_md_iq2|"
  "r4d_ds41_ggml_mdd|"
  "r4d_ds41_ggml_mdd_iq2|"
  "r4d_ds41_ggml_tiled|"
  "r4d_ds41_ggml_wm_iq|"
  "r4d_ds41_ggml_wm_q|"
  "r4d_ds41_ggml_wm_q2|"
  # gemm_nt_ggml / logits_gemm_ggml at decode heights over IQ2_XXS and Q8_0 blocks: the bf16 WMMA
  # with the weight as the B operand (called from r4d_ds41_ggml's gg_gemm).
  "r4d_ggml_wmma|"
  # Blocks a row keeps for an output buffer, freed with the memory they serve (r4d_keyed.h).
  "r4d_keyed|"
  # DeepSeek-V4.1-Flash: the elementwise and small ops, and the sparse attention and its indexer.
  "r4d_ds41_elem|"
  "r4d_ds41_sparse|"
  # gemm_nt_ggml / logits_gemm_ggml's decode band in the multi-row form (every weight block dequantised once for
  # all the call's rows, the stock kernel's bits), taken at the shapes of the measured table where it is faster.
  "r4d_ds41_ggml_mr|"
  # The DSpark Markov walk over the whole vocabulary, a step on a vocabulary shard (dspark_walk_step); declared by
  # deepseek41 only with the `dspark-walk` setting on.
  "r4d_ds41_walk|"
  # Hy4Flash RDNA4 kernels
  "r4d_mla_sink|"
  "r4d_mla_kv_bf16|"
  "r4d_attn_kv_sink_h256|"
  "r4d_idx_pool_gated_f32|"
  "r4d_idx_score_bf16|"
  "r4d_qsa_work_pool_tail_bf16|"
  "r4d_engram_bf16|"
  "r4d_ihc_bf16|"
  "r4d_ar_ihc_junction|"
  "r4d_dfly|"
  "r4d_idx_util|"
)

set(R4D_SRC "")
foreach(u ${R4D_UNITS})
  string(REPLACE "|" ";" parts "${u}")
  list(GET parts 0 unit)
  list(LENGTH parts n)
  set(extra "")
  if(n GREATER 1)
    list(GET parts 1 extra)
  endif()
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "libr4d unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  if(extra)
    set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${extra}")
  endif()
  list(APPEND R4D_SRC "${src}")
endforeach()

# The host sources are declaration only: the row table, weight layouts and relayouts, operand
# descriptions and fusion claims. They are pure host C++ that includes neither r4d.h nor
# hip_runtime.h, so these tables compile and can be inspected without ROCm.
set(R4D_DECLARATION r4d_rows.cpp r4d_layout.cpp r4d_fp8_layout.cpp r4d_iqr_layout.cpp r4d_shapes.cpp
                    r4d_fuse.cpp r4d_hsimd.cpp)
# The relayouts' hot loops, once per CPU level (r4d_hsimd.h); r4d_hsimd.cpp picks one at runtime.
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/RadSimdLevels.cmake)
rad_simd_level_objects(r4d_hsimd ${CMAKE_CURRENT_SOURCE_DIR}/r4d_hsimd_kernels.cpp R4D_HSIMD_OBJS
                       DEFINE R4D_HSIMD_LEVEL INCLUDES ${CMAKE_CURRENT_SOURCE_DIR})
list(APPEND R4D_DECLARATION ${R4D_HSIMD_OBJS})

# The native-block GEMMs' layout (planes -> llama.cpp's blocks) uses libquant's one definition of the
# blocks, compiled in when libquant's sources are beside libr4d (in radiance's tree).
set(R4D_GGML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../libquant)
if(EXISTS ${R4D_GGML_DIR}/lq_ggml_planes.cpp)
  list(APPEND R4D_DECLARATION r4d_ds41_ggml_layout.cpp ${R4D_GGML_DIR}/lq_ggml_planes.cpp
       ${R4D_GGML_DIR}/lq_ggml_dequant.cpp ${R4D_GGML_DIR}/lq_ggml_tables.cpp)
  set(R4D_HAVE_GGML 1)
endif()

rad_add_plugin(libr4d kernels
  SOURCES     ${R4D_DECLARATION}
  HIP_SOURCES ${R4D_SRC}
  GPU_TARGETS ${R4D_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(libr4d PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)
if(R4D_HAVE_GGML)
  target_compile_definitions(libr4d PRIVATE R4D_HAVE_GGML=1)
  target_include_directories(libr4d PRIVATE ${R4D_GGML_DIR})
endif()

# Catalogue dump: prints every row and, on a card, calls each launch with a minimal valid input, to
# catch transcription errors in the constraint table. It dlopens the plugin so an undefined symbol
# in the .so is caught too.
add_executable(r4d_selftest ${CMAKE_CURRENT_SOURCE_DIR}/r4d_selftest.cpp)
# Links the HIP runtime to allocate the device buffers it feeds the kernels.
target_link_libraries(r4d_selftest PRIVATE radiance::abi ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
target_include_directories(r4d_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(r4d_selftest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# Installed beside the tools, so the image can run the rows' own card checks without a build tree:
#   r4d_selftest /opt/radiance/share/radiance/kernels/libr4d.so [--case <row>]
# The collective cases need every card of the box in the container.
install(TARGETS r4d_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# C++17: at C++20 clang tightens the address-space check on
# __builtin_amdgcn_global_load_tr_b128_v8i16 in r4d_common.h. Kernel cost figures are for C++17.
set_target_properties(libr4d PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
