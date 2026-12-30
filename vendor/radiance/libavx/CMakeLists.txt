# libavx -- the conventional op vocabulary in hand-written x86 SIMD, dispatched by CPU feature.
#
# This build is what makes runtime dispatch safe:
#
#   The kernels are compiled four times, once per ISA level, into OBJECT libraries with different
#   -m flags and AVX_LEVEL=0..3. avx_vec.h wraps each level in its own inline namespace; without
#   that the linker would keep one definition (e.g. of avx::row_to_f32) for all four tables, and
#   the scalar path could execute AVX-512 and fault.
#
#   The dispatcher and registry are compiled at baseline with no -m flags, because they decide
#   which levels may run. This depends on the flags, not the source: with -mavx512f the compiler
#   may auto-vectorise code that has no intrinsics.
#
#   No -march=native: the .so is copied to other machines and dlopened by an engine that does not
#   know its target, so it would SIGILL on older CPUs before main.
#
# The root CMakeLists adds this directory on every x86-64 build; these are the production host
# kernels (e.g. the n-gram embedding gather when placed on the host). It also builds standalone
# against an installed radiance, like any third-party plugin:
# `cmake -S libavx -B build-avx -DCMAKE_PREFIX_PATH=<radiance prefix>`. That needs no ROCm, and
# the checker's oracle is then the installed reference library.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libavx LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

# The harnesses go beside the plugin in the build's $RADIANCE_HOME; the loader ignores non-.so files.
set(AVX_OUT_DIR ${RAD_PLUGIN_OUT}/kernels)

# ============================ the four ISA levels ============================
# Every kernel translation unit. The baseline sources belong to the plugin target below.
set(AVX_KERNEL_SRC
  avx_support.cpp
  avx_table.cpp
  avx_elementwise.cpp
  avx_norm.cpp
  avx_hc.cpp
  avx_wres.cpp
  avx_glm.cpp
  avx_ernie.cpp
  avx_dsa.cpp
  avx_sdsa.cpp
  avx_mla.cpp
  avx_quant.cpp
  avx_gemm.cpp
  avx_trellis.cpp
  avx_gemm_tile.cpp
  avx_planes.cpp
  avx_lora.cpp
  avx_sparse_kv.cpp
  avx_ggml.cpp
  avx_attn.cpp
  avx_kvstream.cpp
  avx_pixtral.cpp
  avx_ds41.cpp
  avx_sam_attn.cpp
  avx_qsa.cpp
  avx_moe.cpp
  avx_gdn.cpp
  avx_gdp.cpp
  avx_rda.cpp
  avx_ssd.cpp
  avx_sample.cpp
  avx_misc.cpp
  avx_gen.cpp
  avx_gen_attn.cpp
  avx_video.cpp
  avx_wan.cpp
  avx_ltx.cpp
  avx_vsa.cpp
  avx_block_sparse.cpp
  avx_audio.cpp
  avx_lili.cpp
  avx_attn_res.cpp
  avx_hy4.cpp
)

# The flag sets, written out because each states which instructions the object may contain.
#
#   0 scalar  x86-64 baseline (SSE2).
#   1 avx     -mavx only. F16C and FMA are separate CPUID bits (Ivy Bridge, Haswell); requiring them
#             would fault on the Sandy Bridge parts this level exists for.
#   2 avx2    -mavx2 -mfma -mf16c, which ship together.
#   3 avx512  F + BW + DQ + VL (the conjunction avx_dispatch.cpp checks) plus the AVX2 set. No
#             avx512bf16 / avx512vnni: many AVX-512 parts lack them (avx_vec.h converts bf16 with
#             integer ops instead of vcvtneps2bf16).
set(AVX_FLAGS_0 "")
set(AVX_FLAGS_1 -mavx)
set(AVX_FLAGS_2 -mavx2 -mfma -mf16c)
set(AVX_FLAGS_3 -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx2 -mfma -mf16c)

find_package(OpenMP QUIET)

foreach(lvl RANGE 0 3)
  add_library(avx_lvl${lvl} OBJECT ${AVX_KERNEL_SRC})
  target_compile_definitions(avx_lvl${lvl} PRIVATE AVX_LEVEL=${lvl})
  target_link_libraries(avx_lvl${lvl} PRIVATE radiance::abi)
  target_include_directories(avx_lvl${lvl} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(avx_lvl${lvl} PRIVATE ${AVX_FLAGS_${lvl}}
    # Contraction is allowed, unlike libref (the oracle, which must not contract). libavx is checked
    # against it to a tolerance, and vectorised reductions are not bit-exact anyway, so FMA is kept.
    -ffp-contract=fast
    # No -ffast-math: it assumes no NaN/Inf and no signed zero, and these ops rely on them (a masked
    # logit is -inf; an attention row with no valid keys carries a NaN through the online softmax).
    # The checker compares the finiteness pattern before any value.
    -fno-math-errno)
  set_property(TARGET avx_lvl${lvl} PROPERTY POSITION_INDEPENDENT_CODE ON)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(avx_lvl${lvl} PRIVATE OpenMP::OpenMP_CXX)
  endif()
endforeach()

# Sampler outputs are token ids and thresholded candidate masks, where a 1-ulp FMA contraction
# in `cum += exp(v - mx) * inv` flips a boundary draw.
set_source_files_properties(avx_sample.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)

# Trellis dots are exact integers. Keep the two scale multiplies and the add in
# libref's order too, including the scalar tail of a tile.
set_source_files_properties(avx_trellis.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)

# randn_lanes, flow_euler, and flow_x0_step are bit-exact with libref (tol=0.0 in avx_check_hand);
# Clang AVX-512 FMA contraction under -ffp-contract=fast diverges by 1-2 ulp.
set_source_files_properties(avx_gen.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)

# The GEMMs over llama.cpp's native blocks dequantise with libquant's one definition of them, its
# sources compiled once into the plugin as libref compiles them (nothing is linked, so abi/ stays the
# whole contract), and read by every level. Out of tree, where libquant's sources are not beside
# libavx, the ops have no row.
set(AVX_GGML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../libquant)
set(AVX_GGML_SRC)
if(EXISTS ${AVX_GGML_DIR}/lq_ggml_planes.cpp)
  set(AVX_GGML_SRC ${AVX_GGML_DIR}/lq_ggml_planes.cpp ${AVX_GGML_DIR}/lq_ggml_dequant.cpp
                   ${AVX_GGML_DIR}/lq_ggml_tables.cpp)
  set_source_files_properties(${AVX_GGML_SRC} PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
  foreach(lvl RANGE 0 3)
    target_compile_definitions(avx_lvl${lvl} PRIVATE AVX_HAVE_GGML=1)
    target_include_directories(avx_lvl${lvl} PRIVATE ${AVX_GGML_DIR})
  endforeach()
endif()

# ============================ the plugin ============================
# Baseline sources. avx_ngram.cpp is also here because it holds the embedding gather's row cache
# and reader thread, which must exist once per process, not once per level.
set(AVX_BASELINE_SRC avx_dispatch.cpp avx_registry.cpp avx_ngram.cpp ${AVX_GGML_SRC})

rad_add_plugin(libavx kernels SOURCES ${AVX_BASELINE_SRC} INCLUDES ${CMAKE_CURRENT_SOURCE_DIR})

if(AVX_GGML_SRC)
  target_compile_definitions(libavx PRIVATE AVX_HAVE_GGML=1)
  target_include_directories(libavx PRIVATE ${AVX_GGML_DIR})
endif()
foreach(lvl RANGE 0 3)
  target_link_libraries(libavx PRIVATE avx_lvl${lvl})
endforeach()
find_package(Threads REQUIRED)
target_link_libraries(libavx PRIVATE Threads::Threads)
if(OpenMP_CXX_FOUND)
  target_link_libraries(libavx PRIVATE OpenMP::OpenMP_CXX)
else()
  message(STATUS "libavx: no OpenMP -- the plugin will run single-threaded")
endif()

# ============================ the harnesses ============================
# The harnesses dlopen both plugins by path and link neither, so they exercise the exact .so the
# engine would load, in either build or against a plugin built elsewhere.
if(RAD_BUILD_TESTS OR CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  add_library(rad_avx_cases_obj OBJECT avx_cases.cpp)
  target_include_directories(rad_avx_cases_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(rad_avx_cases_obj PRIVATE radiance::abi)

  add_executable(rad-avx-check avx_check.cpp avx_check_hand.cpp avx_check_rows.cpp)
  target_include_directories(rad-avx-check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(rad-avx-check PRIVATE rad_avx_cases_obj radiance::abi ${CMAKE_DL_LIBS} Threads::Threads)
  # In the source tree the checker also decodes weights with the core's own decoder, an oracle
  # independent of both plugins (avx_check_hand.cpp). One source file, not the core library.
  if(TARGET rad_core)
    target_sources(rad-avx-check PRIVATE ${CMAKE_SOURCE_DIR}/core/format/encoding.cpp
                                         ${CMAKE_SOURCE_DIR}/core/util/rowpool.cpp)
    target_include_directories(rad-avx-check PRIVATE ${CMAKE_SOURCE_DIR}/core)
    target_compile_definitions(rad-avx-check PRIVATE AVX_CHECK_CORE_DECODER=1)
  endif()
  set_target_properties(rad-avx-check PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${AVX_OUT_DIR})

  add_executable(rad-avx-bench avx_bench.cpp)
  target_include_directories(rad-avx-bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(rad-avx-bench PRIVATE rad_avx_cases_obj radiance::abi ${CMAKE_DL_LIBS})
  set_target_properties(rad-avx-bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${AVX_OUT_DIR})
  if(OpenMP_CXX_FOUND)
    target_link_libraries(rad-avx-bench PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()
