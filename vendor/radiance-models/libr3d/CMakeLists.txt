# libr3d serves RDNA3 only, declared here and nowhere else. Its kernels rely on wave32 and on
# instructions RDNA3 has: v_dot2acc_f32_f16 and the 16x16x16 v_wmma wave-matrix family for the
# matrix work, v_cvt_pkrtz_f16_f32, DPP16 and v_permlanex16. The GEMM rows carry two arms each,
# the dot2 pairs and the wave matrix, points of the row's `impl` axis the tune cache picks per
# shape per machine. The kernels do not use gfx12-only instructions such as global_load_tr_b128,
# and they decode every quantised weight in software: the lane map, not a missing instruction, is
# the reason.
#
# A build targeting other cards skips libr3d. Without a device kernel library the engine refuses ops
# only a reference library implements, unless --debug-accept-reference-kernels is passed (spec §17).
# libr4d is the kernel library for gfx12, libr3d for gfx11.
#
# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S libr3d -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`, naming the HIP compiler as for
# the tree); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libr3d LANGUAGES CXX HIP)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

# `^gfx11` matches the family: gfx1100, gfx1101, gfx1102, gfx1103, gfx1150, gfx1151 and
# `gfx11-generic`, as `^gfx12` does for libr4d. The RDNA3 chips differ in CU count and clock, not in
# the instructions these kernels issue, so one code object per family serves them all. A build
# listing both a chip and the family gets both, and the engine prefers the chip's object
# (docs/PLUGIN.md §10).
rad_plugin_gpu_targets(R3D_GPU_TARGETS "^gfx11")
if("gfx11-generic" IN_LIST R3D_GPU_TARGETS)
  list(FILTER R3D_GPU_TARGETS EXCLUDE REGEX "^gfx115[0-9]$")
endif()
if(NOT R3D_GPU_TARGETS)
  message(STATUS
    "libr3d: RDNA3 (gfx11xx) only, and this build targets ${RAD_GPU_TARGETS} -- not built")
  return()
endif()

# R3D_UNITS lists libr3d's device translation units, as "unit|extra flags".
#
# Every unit is compiled -ffp-contract=off (rad_hipify sets it on all HIP sources). libref
# accumulates in f32 with no FMA and no reassociation (ref_common.h), and a contracted kernel would
# disagree with that oracle. It also keeps the instruction counts quoted in kernel comments true.

# Kernels and the declaration (row table, operand descriptions) share one directory. Every entry
# point takes `(const RadArgs*, RadStream)` and sits beside its kernel. The plugin links rad_abi
# only, like an out-of-tree plugin.

set(R3D_UNITS
  # RDNA3-specific rmsnorm_quant_fp8 (wave32 e4m3x2_pack).
  "r3d_model_bf16|"
  # NemoChonk-Nano's (mistrallarge5) elementwise ops: the clamped relu^2 between its expert GEMMs
  # and the wide residual's read and write ports (the gfx11 copy of libr4d's).
  "r3d_nemochonk_elem_bf16|"
  # NemoChonk's sparse attention quantisers: the indexer's power-of-two E4M3 rows and the
  # 528-byte FP8 KV row, through the software E4M3 encoder.
  "r3d_quant_pow2_e4m3|"
  # NemoChonk's sparse MQA core at head_dim 256 (libr4d's kernel in the gfx11 WMMA layout).
  "r3d_attn_mqa_sparse_h256|"
  # NemoChonk's gated DeltaProduct: gdp_update and gdp_chunk (libr4d's kernels, gfx11 layout).
  "r3d_gdp|"
  # dsa_token_score below 16 heads (NemoChonk's indexer has 4).
  "r3d_dsa_token_score_lanes|"
  # qk_norm_rope on a per-head grid: one block a (token, head), libgeneric's neox body.
  "r3d_qk_norm_rope|"
  # A weight's leading bytes read into the on-die cache beside a collective; writes nothing.
  "r3d_prefetch|"
  # The rotated int4 / int6 KV caches' store (kv-cache-dtype i4r, i6r; abi/rad_kv_i4r.h).
  "r3d_kv_store_i4r|"
  # The sampler's pre-filters: penalties, DRY, the n-gram ban, the bitmask, and the logprobs
  # summary, which reads the logits plane once (the reference reads it three times).
  # The gated MLP band: GEMM, gate and output quantiser in one launch, so the [M,N] intermediate
  # is never written to memory.
  "r3d_gemm_fp8a8_gated|"
  # The vocab projection at decode: U2 codes, int8 activations, a joined scale+zero operand.
  "r3d_gemm_nt_q_w2a8|"
  # The vocabulary projection at both heights: the head streamed for M <= 16, tiled above it.
  "r3d_vocab_bf16|"
  # The vocabulary projection over an int8 head whose rows carry their own bf16 scales.
  "r3d_logits_gemm_i8|"
  # The vocabulary projection at M <= 16 (the verify step): a wave a weight row, activations in LDS.
  "r3d_logits_verify_bf16|"
  # The tiled GEMM on the wave-matrix: the compute-dual of the ALU fdot2 tile above.
  "r3d_vocab_bf16_wmma|"
  # The quantised GEMM at prefill heights.
  "r3d_gemm_fp8a8_tiled|"
  # The OCP-MXFP4 weight against the fp8 activation, both heights: e2m1 codes with one e8m0 scale
  # per 32 of K, the block's partials scaled at the block boundary.
  "r3d_gemm_mxfp4a8|"
  "r3d_gemm_inta8|"
  "r3d_gemm_w4a8_skinny|"
  # The wave-matrix arm of the w8a8 grid: V_WMMA_I32_16X16X16_IU8 chains an exact i32 group
  # sub-sum, the group term the reference's. The `impl` point of the dot2 arm's row.
  "r3d_gemm_inta8_wmma|"
  # The w8a8 wave-matrix arm at prefill heights (17 <= M <= 127): two 16-row tiles a wave, the
  # weight column reused over the tiles, the group term the reference.
  "r3d_gemm_w8a8_nt_m64|"
  # libhalo's wa8 tiled family: the w4a8 prefill and w8a8 large-M forms over one templated
  # kernel, the rows' tile axis naming the compiled arms.
  "r3dh_gemm_wa8_tiled|"
  # The int8 trunk GEMM (i8a8, i8a8h): the same wave-matrix walk over row-major codes, the
  # activation's scale per (row, group) and a bf16 weight scale, at every M.
  "r3d_gemm_i8a8|"
  # Paged attention at head_dim 128: the decode leg (one head group a workgroup, 16-token tiles,
  # split-KV) and the prefill leg (a 16-token query tile staged in LDS), over a bf16 or an E4M3
  # cache. The walk is shared; the tile is what a workgroup stages once and every wave consumes.
  "r3d_attn_paged_h128|"
  # Paged split-KV decode at head_dim 256 over the int8 KV cache, ported from libhalo (r3dh_ headers).
  "r3d_attn_decode_h256|"
  # Paged causal prefill at head_dim 256 over the int8 KV cache, libhalo's body (r3dh_ headers).
  "r3d_attn_prefill_h256|"
  # libhalo's windowed paged attention (scalar split-KV and wave-matrix), head_dim 256 / gqa 2 and
  # 512 / gqa 8, bf16 and int8 caches.
  "r3dh_attn_window|"
  # libhalo's relative-position attention (attn_paged_rel): split-KV decode, packed WMMA verify,
  # WMMA prefill and the generic fallback, head_dim 128 at gqa 1..8, bf16 and int8 caches.
  "r3dh_attn_rel|"
  # libhalo's video sparse attention (halo_vsa.hip): vsa_select's tile selection and attn_vsa's
  # block-sparse attention, head_dim 128 at 4x4x4 tiles, bf16 with the int8 Q.K and fp8 P.V forms.
  "r3dh_vsa|"
  # libr4d's ERNIE-5.5 HCA & VHA (r4d_hca.hip): the scalar kernels of the value-head postmix
  # (flat and split forms) and the HCA compressor and latent MQA; the gfx12 WMMA fast paths are
  # not portable to the RDNA3 wave-matrix layout and are left to libr4d (see the unit's header).
  "r3dh_hca|"
  # libhalo's Nemotron embedder attention (halo_nemotron_bf16.hip): the three-pass eager
  # whole-segment attention at head_dim 64 and 128, pitched active rows.
  "r3dh_nemotron|"
  # libhalo's SAM tower attention (halo_sam_attn_bf16.hip): windowed tiles with a decomposed
  # relative-position term, head_dim 64, SIMT and WMMA paths.
  "r3dh_sam_attn|"
  # libr4d's UMT5 signed relative-position attention (r4d_attn_dense_bf16.hip's UMT5 section):
  # pure scalar, head_dim 64, up to 512 tokens a sequence.
  "r3dh_attn_umt5|"
  # libr4d's Inkling 2 block-attention residuals (r4d_inkling.hip's attn_res_mix3/4 section):
  # three- and four-query mixes sharing states and cur reads, pure scalar.
  "r3dh_attn_res_mix|"
  # libhalo's wide-head dense kernel (halo_attn_gen.hip) at head_dim 640 and 1024: libr4d's
  # attn_dense_h640/h1024 rows' gfx11 instantiation (the kernel is HD-generic, the LDS fixed).
  "r3dh_attn_wide|"
  # Absorbed MLA: the per-head projections (absorb/expand through the shared latent weight).
  "r3d_mla_project|"
  # Dense causal latent attention over a paged [latent | rope] cache: a wave a (row, head), the
  # score one wave sum, split history with an f32 partial merge, the optional head gate.
  "r3d_mla_attn_paged|"
  # Inkling 2's drafter-side fusions (libr4d's r4d_inkling.hip): loop_ctl, loop_ctl_blend,
  # plane_copy, kv_clip_norm_store (bf16 and int8 caches) and qr_l2_clip.
  "r3d_inkling|"
  # Absorbed MLA over the shared latent cache (libr4d's vectorised wave kernel): the wave, matrix
  # and rows forms over a bf16 or an E4M3 cache.
  "r3d_mla|"
  # The Lightning Indexer's block score (libr4d's r4d_dsa.hip): the FP8 dots vectorised f32,
  # gfx11 having no fp8 matrix unit.
  "r3d_dsa|"
  # ERNIE-5.5 D-layer's token-level indexer and sparse absorbed MLA (libr4d's r4d_ernie_dsa.hip):
  # index store, token score (vectorised), the radix token select, and the sparse wave kernels.
  "r3d_ernie_dsa|"
  # DeepSeek-V4.1's DSpark Markov walk (libr4d's r4d_ds41_walk.hip): one step on a rank's
  # vocabulary shard, the fma chain and the u64 key libr4d's own.
  "r3d_ds41_walk|"
  # DeepSeek-V4.1's elem ops (libr4d's r4d_ds41_elem.hip): token_map, ds41_rope_rows, softmax_pool,
  # entry_store, embed_lookup_planes, ds41_vit_rope2d, ds41_pack3x3 and ds41_span_rows.
  "r3d_ds41_elem|"
  # The mHC family (libr4d's r4d_ds41_elem.hip): the projection with its gates and Sinkhorn
  # mixing, the collapse, and the two fused collapse+norm chains.
  "r3d_mhc|"
  # DeepSeek-V4.1's sparse indexer (libr4d's r4d_ds41_sparse.hip): index score, the two-level
  # candidates pass and the exact radix top-k; the scalar kernel serves every height.
  "r3d_ds41_sparse|"
  # The sampler's spine: the row's top-R in one scan, and the stages that turn the candidate plane
  # the top-R produces into one token -- argmax, temp, top-k, the draw, and the four narrowings.
  # Activation quantisation: per-(row, group) symmetric E4M3 and int8, the gated form that
  # quantises a silu-gated pair, and the dequantise that reads a container's own quantised weights.
  "r3d_quant_fp8|"
  "r3d_had_quant|"
  "r3d_quant_cols_fp8|"
  # gated_had_quant_i8g at group 128, any n % 128, libhalo's kernel (r3dh_ headers); the gated IQR GEMM's second launch.
  "r3dh_gated_quant|"
  "r3d_rmsnorm_had_quant_i8g|"
  # The skinny bf16/f16 GEMM for decode, M <= 16 (dot2 arm + WMMA arm).
  "r3d_gemm_dt16_nt_m16|"
  "r3d_gemm_dt16_nt_m16_wmma|"
  # The wave-matrix bf16 GEMM for the M = 17..127 band: MT 16-row tiles a block, the B-fragment
  # reused over the tiles so the weight stream is read once per 16-column tile.
  "r3d_gemm_bf16_nt_m64_wmma|"
  # The 4-bit and 5-bit weight against an f16 activation, M up to 64.
  "r3d_gemm_wa16_nt_m64|"
  "r3dh_gdn_recurrent_update|"
  "r3dh_gemm_i8a8|"
  "r3dh_gemm_bf16x12_nt_m64|"
  "r3dh_gemm_w2a8_nt|"
  "r3dh_hc_bf16|"
  "r3dh_hc_read|"
  "r3dh_logits_gemm_bf16|"
  "r3dh_scale_rows|"
  "r3d_gdn_conv_recurrent_update_had|"
  # The conv+recurrent fold over a tree verify (libr4d's TREE kernel): anchor form, the state in
  # registers stays the anchor and each row is computed from it in low-rank form.
  "r3d_gdn_tree_fold|"
  # Mixture of experts: each routing weight times its expert's own scale, in place.
  # The router: softmax over the expert logits, the top_k by value, renormalised if `norm`.
  "r3d_moe_router_topk_bf16|"
  # router_gemm_topk_scatter as one launch: the GEMM's split partials, the last-arriving block
  # reduces, selects the top-k and sorts.
  "r3d_router_gemm_scatter|"
  "r3dh_router_gemm_scatter|"
  # The routed slots' stable counting sort (the small form, one workgroup).
  "r3d_moe_scatter|"
  # Fold the expert outputs back to the token (the gather, and the inverse-table form).
  "r3d_moe_gather|"
  # The grouped integer MoE GEMMs (w4a4, w4a8, i8a8/i8a8h).
  "r3d_moe_gemm_int|"
  "r3dh_moe_gemm_q|"
  "r3dh_moe_gemv|"
  "r3d_gemm_fp8a8_bias|"
  "r3d_gemm_fp8a8_short|"
  # The grouped E4M3 x E4M3 GEMM (moe_gemm_q mod2 and mod4).
  "r3d_moe_gemm_q|"
  # The grouped GEMM with unquantised bf16 experts: the same run-walk / gather as moe_gemm_q, the
  # bf16 operands loaded straight into the bf16 wave-matrix fragments (f32 accumulate), no decode.
  "r3d_moe_gemm_bf16|"
  # The grouped GEMM with canonical MXFP4 experts: E2M1 codes (two a byte) decoded exactly to E4M3
  # and run on the f16 wave-matrix, the E8M0 scales folded in f32 per 32 of K.
  "r3d_moe_gemm_mxfp4a8|"
  "r3d_moe_gemm_fp8_f32scale|"
  # The same shape over a block-scaled fp8 weight, decoded to f16 exactly (E4M3's four exponent bits
  # and three mantissa bits are a subset of f16's), and over int8 codes.
  "r3d_gemm_fp8a16_nt_m1|"
  # DeepSeek-V4.1's elem ops, worker G-tail's ledger (libr4d's r4d_ds41_elem.hip): Engram's
  # normalised-dot gated write. A distinct file from port2/h-mla-ds41's r3d_ds41_elem.hip (worker
  # H's eight other bodies) so the two branches merge additively -- the naming decision is in the
  # unit's header. Batches D2/D3 add the six roundtrip bodies and the two router bodies here.
  "r3d_ds41_elem_g|"
  # A row in r3d_rows.cpp must name an entry point defined by one of these units: an undefined
  # symbol makes the whole plugin fail to load.
)

set(R3D_SRC "")
foreach(u ${R3D_UNITS})
  string(REPLACE "|" ";" parts "${u}")
  list(GET parts 0 unit)
  list(LENGTH parts n)
  set(extra "")
  if(n GREATER 1)
    list(GET parts 1 extra)
  endif()
  set(src "${CMAKE_CURRENT_SOURCE_DIR}/${unit}.hip")
  if(NOT EXISTS "${src}")
    message(FATAL_ERROR "libr3d unit ${unit}.hip is missing from ${CMAKE_CURRENT_SOURCE_DIR}")
  endif()
  if(extra)
    set_source_files_properties("${src}" PROPERTIES COMPILE_OPTIONS "${extra}")
  endif()
  list(APPEND R3D_SRC "${src}")
endforeach()

# These kernels use the gfx11 wave32 instructions shared by RDNA3 and Strix Halo.
# Compile the same sources from libhalo directly so both libraries stay in sync without forks.
list(APPEND R3D_SRC
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_ar_entry.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_ar_gather_2rank.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_ar_gather_Nrank.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_ar_ln_had_quant_i8.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_ar_oneshot_2rank_exact.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_ar_oneshot_2rank_wht6.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_ar_oneshot_Nrank_exact.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_ar_twoshot_Nrank_exact.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_ar_twoshot_Nrank_ti8.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_attn_gen.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_attn_dense_bf16.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_attn_vit_h72_bf16.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_conv2d_nhwc.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_fused_quant_fp8.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_gdn_chunk_scan.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_gdn_kkt_solve.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_gemm_bf16_nt_m16.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_gemm_bf16_nt_m64.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_gemm_bf16_nt_tiled.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_gemm_nt_bias.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_lora_bf16.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_moe.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_mtp_enter.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_qsa_score_bf16.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_quant_act_fp8.hip"
  "${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_rmsnorm_quant_i8.hip")

# The host sources are declaration only: the row table and the operand descriptions. They are pure
# host C++ that includes neither r3d.h nor hip_runtime.h, so the tables compile and can be inspected
# without ROCm. On every gfx11 target the dense and routed IQR rows add their reversible host weight
# layouts.
set(R3D_DECLARATION r3d_rows.cpp r3d_shapes.cpp r3d_fuse.cpp r3dh_bf16x12_layout.cpp
                    ${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_layout.cpp
                    ${CMAKE_CURRENT_SOURCE_DIR}/../libhalo/halo_fp8_layout.cpp)
list(APPEND R3D_SRC ${CMAKE_CURRENT_SOURCE_DIR}/r3d_gemm_iqr.hip)
list(APPEND R3D_SRC "${CMAKE_CURRENT_SOURCE_DIR}/r3dh_moe_iqr.hip")
list(APPEND R3D_SRC "${CMAKE_CURRENT_SOURCE_DIR}/r3dh_moe_gemm_iqr.hip")
list(APPEND R3D_SRC "${CMAKE_CURRENT_SOURCE_DIR}/r3dh_gemm_iqr.hip")
list(APPEND R3D_DECLARATION r3d_iqr_layout.cpp r3dh_moe_iqr_layout.cpp r3dh_iqr_layout.cpp)
list(APPEND R3D_SRC "${CMAKE_CURRENT_SOURCE_DIR}/r3dh_logits_vocab.hip")

# libr3d's own host SIMD implementation for the IQR relayout's trellis transpose, compiled for
# each CPU instruction level and dispatched at runtime.
include(${CMAKE_CURRENT_LIST_DIR}/../cmake/RadSimdLevels.cmake)
rad_simd_level_objects(r3dh_hsimd_libr3d
                       ${CMAKE_CURRENT_SOURCE_DIR}/r3dh_hsimd_kernels.cpp
                       R3DH_HSIMD_OBJS DEFINE R3DH_HSIMD_LEVEL
                       INCLUDES ${CMAKE_CURRENT_SOURCE_DIR})
list(APPEND R3D_DECLARATION r3dh_hsimd.cpp ${R3DH_HSIMD_OBJS})

rad_add_plugin(libr3d kernels
  SOURCES     ${R3D_DECLARATION}
  HIP_SOURCES ${R3D_SRC}
  GPU_TARGETS ${R3D_GPU_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(libr3d PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../kernelcommon)

# rad_plugin_info's build_target is this build's own target list, spelled as the device reports its
# arch, because the loader warns when a plugin claims a card the running device is not
# (core/plugin/loader.cpp, target_covers). A library built for two archs says two.
string(REPLACE ";" " " R3D_BUILD_TARGET "${R3D_GPU_TARGETS}")
target_compile_definitions(libr3d PRIVATE R3D_BUILD_TARGET="${R3D_BUILD_TARGET}")
# HALO_NO_BF16_STRIDE_SPLIT: skip libhalo's 2/4 KiB LPDDR5X stride-conflict split-K on discrete RDNA3.
target_compile_definitions(libr3d PRIVATE R3D_DENSE_IQR R3D_EXPERT_IQR HALO_QUANT_SINGLE_PASS
                                          HALO_NO_BF16_STRIDE_SPLIT)

# Catalogue dump: prints every row and, on a card, calls each launch with a minimal valid input, to
# catch transcription errors in the constraint table. It dlopens the plugin so an undefined symbol
# in the .so is caught too.
add_executable(r3d_selftest ${CMAKE_CURRENT_SOURCE_DIR}/r3d_selftest.cpp)
# Links the HIP runtime to allocate the device buffers it feeds the kernels.
target_link_libraries(r3d_selftest PRIVATE radiance::abi ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
target_include_directories(r3d_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# The by-value cases mirror libref's arithmetic on the host and compare bit for bit, so the mirrors
# must round where libref rounds: no fused multiply-add from this compiler either.
target_compile_options(r3d_selftest PRIVATE -ffp-contract=off)
# The selftest's device phase (the per-row launch) needs the HIP runtime, which this build has.
target_compile_definitions(r3d_selftest PRIVATE RAD_HAVE_HIP)
set_target_properties(r3d_selftest PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
# Installed beside the tools, so the image can run the rows' own card checks without a build tree:
#   r3d_selftest <home>/kernels/libr3d.so [--case <row>]
install(TARGETS r3d_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# C++17, the standard all radiance plugins build device code with.
set_target_properties(libr3d PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
