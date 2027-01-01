find_package(Threads REQUIRED)

llama_add_compile_flags()

function(llama_build source)
    set(TEST_SOURCES ${source} ${ARGN})

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_link_libraries(${TEST_TARGET} PRIVATE llama llama-common)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE llama-common)

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge          ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm      ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4           ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt               ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2             ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact            ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder         ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

llama_build(test-recurrent-state-rollback.cpp)
llama_build(test-gdn-replay.cpp) # [TAG_GDN_REPLAY] "ops": replay vs planes per backend (memcmp); with -m: LLAMA_GDN_REPLAY 0 vs 1 at the llama level (not a ctest)

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp)
    llama_build_and_test(test-sampling.cpp)
    llama_build_and_test(test-reasoning-budget.cpp)
    llama_build_and_test(test-grammar-parser.cpp)
    llama_build_and_test(test-grammar-integration.cpp)
    llama_build_and_test(test-llama-grammar.cpp)
    llama_build_and_test(test-batch-alloc.cpp)
    llama_build_and_test(test-kq-mask-meta.cpp) # [TAG_KQ_VIS] uses internal llama_kv_cells / fill functions
    llama_build_and_test(test-kv-seq-rm-counted.cpp) # [TAG_T2_SEQ_RM_COUNTED] counted top-down seq_rm vs the full scan (fuzz + negative control)
    llama_build_and_test(test-qsa-select.cpp) # [TAG_QSA_WHOLE_BLOCKS] QSA_TOP_K both forms vs the HF reference port; the knob parser
    llama_build_and_test(test-qsa-census-inc.cpp) # [TAG_QSA_CENSUS_INC] incremental census + plan vs the frozen reference (10^4 fuzzed sequences + negative controls)
    llama_test(test-qsa-census-inc NAME test-qsa-census-inc-whole-blocks ARGS 2000 7 fuzz)
    set_tests_properties(test-qsa-census-inc-whole-blocks PROPERTIES ENVIRONMENT "LLAMA_QSA_WHOLE_BLOCKS=1")
    llama_build(test-kq-vis-fill-bench.cpp)     # [TAG_KQVIS_PROF] CPU microbench of the KQ mask vs metadata fills (not a ctest)
    llama_build(test-vk-graph-order.cpp)        # [TAG_HC_MIX_TAIL] fusion/dispatch order through ggml_backend_sched + graph_optimize on a GPU (not a ctest)
    llama_build(test-qwen4exp-merge.cpp)        # [TAG_MERGE_ROWS] merged vs separate projections, bytewise, through ggml_backend_sched on a GPU (not a ctest)
    llama_build(test-qwen4exp-merge-e2e.cpp)    # [TAG_MERGE_ROWS] logits hashes of a real model per decode call, for merged-vs-unmerged runs (not a ctest)
    llama_build(test-qwen4exp-hc-merge-kproof.cpp) # [TAG_HC_MERGE_KPROOF] P3: hc_down + hc_inject merged vs separate, bitwise, real weights (not a ctest)
    llama_build(test-fa-prefill-exact.cpp)      # [TAG_FA1] FLASH_ATTN_EXT output hash + timing at the Flash-Next prefill shapes, for build-vs-build bit identity (not a ctest)
    llama_build_and_test(test-kq-vis-fill-equiv.cpp) # [TAG_KQ_VIS_FILL] randomized fill equivalence vs the pre-P3-F1 fill
    target_compile_definitions(test-kq-vis-fill-equiv PRIVATE LLAMA_KV_CELLS_H_PATH="${PROJECT_SOURCE_DIR}/src/llama-kv-cells.h") # its rebase tripwire
    llama_build_and_test(test-chat.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-drift-guard.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}) # [TAG_DRIFT_GUARD] duplicate think-close guard + classifier
    target_include_directories(test-drift-guard PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-drift-guard PRIVATE server-context)
    set_tests_properties(test-drift-guard PROPERTIES SKIP_RETURN_CODE 77) # 77 only with DRIFT_GUARD_ALLOW_SKIP=1 and no GGUF
    llama_build_and_test(test-draft-accept-eog.cpp) # [TAG_UP29638] no draft acceptance after an EOG (both call sites)
    target_include_directories(test-draft-accept-eog PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-draft-accept-eog PRIVATE server-context)
    llama_build_and_test(test-cache-compat-key.cpp) # [TAG_CACHE_COMPAT2] disk cache key v2 + env registry
    target_include_directories(test-cache-compat-key PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-cache-compat-key PRIVATE server-context)
    llama_build_and_test(test-cache-align.cpp) # [TAG_CACHE_ALIGN] byte-aligned prompt-cache splice core (P16e part 1)
    target_include_directories(test-cache-align PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-cache-align PRIVATE server-context)
    llama_build_and_test(test-memory-admission.cpp)
    target_include_directories(test-memory-admission PRIVATE ${PROJECT_SOURCE_DIR}/tools/server ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(test-memory-admission PRIVATE server-context)
    if (LLAMA_BUILD_TOOLS AND LLAMA_BUILD_SERVER AND UNIX)
        llama_build_and_test(test-device-lost.cpp)
        target_include_directories(test-device-lost PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
        target_link_libraries(test-device-lost PRIVATE llama-server-impl)
        set_tests_properties(test-device-lost PROPERTIES TIMEOUT 10)
    endif()
    llama_build_and_test(test-prefix-checkpoint.cpp)
    target_include_directories(test-prefix-checkpoint PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    llama_build_and_test(test-prefix-compatible.cpp)
    target_include_directories(test-prefix-compatible PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    llama_build_and_test(test-cache-cost.cpp)
    target_include_directories(test-cache-cost PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    llama_build_and_test(test-backend-sampling-guard.cpp) # [TAG_BS_GUARD] 0226 backend_sampling support check
    target_include_directories(test-backend-sampling-guard PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-backend-sampling-guard PRIVATE server-context)
    # TODO: disabled on loongarch64 because the ggml-ci node lacks Python 3.8
    if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "loongarch64")
        llama_build_and_test(test-json-schema-to-grammar.cpp   WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
        target_include_directories(test-json-schema-to-grammar PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    endif()

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2     ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt       ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact    ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_build_and_test(test-llama-archs.cpp)
    llama_build_and_test(test-mtp-carrier.cpp) # [TAG_UP28333] MTP carrier at sequence start + restore; random CPU model
    llama_build_and_test(test-mtp-catchup.cpp LABEL mtp) # [TAG_MTP_CATCHUP_NOATTN] attention-free MTP catch-up == full graph (R80.4)
    # [TAG_MTP_QSA] the same paired replay over the sparse MTP draft memory (indexer K in the draft state; stage 3), with
    # the prod QSA env; -mu0: LLAMA_MTP_QSA_MAX_UBATCH=0, the old graph runs every catch-up through the QSA selection
    set(MTP_QSA_TEST_ENV "LLAMA_MTP_QSA=1;LLAMA_QSA_POOLED_CACHE=1;LLAMA_QSA_COMPACT_BIAS=1;LLAMA_QSA_CENSUS_INC=1;LLAMA_QSA_INPUTS_INC=1;LLAMA_QSA_POOL_REMAP=copy;LLAMA_QSA_CHUNK=256;LLAMA_KQ_VIS=1;LLAMA_QSA_VIS=1;LLAMA_QSA_PREFILL=indexed")
    llama_test(test-mtp-catchup NAME test-mtp-device-rows ARGS --device-rows LABEL mtp)
    llama_test(test-mtp-catchup NAME test-mtp-device-rows-qsa ARGS --device-rows LABEL mtp)
    set_tests_properties(test-mtp-device-rows-qsa PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV}")
    llama_test(test-mtp-catchup NAME test-mtp-catchup-qsa LABEL mtp)
    set_tests_properties(test-mtp-catchup-qsa PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV}")
    llama_test(test-mtp-catchup NAME test-mtp-catchup-qsa-mu0 LABEL mtp)
    set_tests_properties(test-mtp-catchup-qsa-mu0 PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_MTP_QSA_MAX_UBATCH=0")
    # [TAG_MULTISLOT] stage 5.1 item 4: homogeneous routing-class scheduling under per-stream KV, N = 64 (np2 / np4)
    target_include_directories(test-mtp-catchup PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-mtp-catchup PRIVATE server-context)
    llama_test(test-mtp-catchup NAME test-mtp-catchup-homog-np2 ARGS --homog 2 LABEL mtp)
    set_tests_properties(test-mtp-catchup-homog-np2 PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_QSA_HOMOGENEOUS=1;LLAMA_QSA_MIN_KV=64")
    llama_test(test-mtp-catchup NAME test-mtp-catchup-homog-np4 ARGS --homog 4 LABEL mtp)
    set_tests_properties(test-mtp-catchup-homog-np4 PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_QSA_HOMOGENEOUS=1;LLAMA_QSA_MIN_KV=64")
    # [TAG_MULTISLOT] stage 5.1 item 5b: the LLAMA_GTT_CONCURRENT_RESERVE_MIB operation-start gate (fake GTT usage file)
    llama_test(test-mtp-catchup NAME test-mtp-catchup-adm-op ARGS --adm-op LABEL mtp)
    # [TAG_MTP_QSA_PHASE] LLAMA_MTP_QSA_PHASE=1: the sparse draft's block phase vs the reference selection (both selection
    # forms of the carrier), and the incremental census == the full one at phase 1
    llama_build_and_test(test-mtp-qsa-phase.cpp LABEL mtp)
    llama_test(test-mtp-qsa-phase NAME test-mtp-qsa-phase-whole-blocks LABEL mtp)
    set_tests_properties(test-mtp-qsa-phase-whole-blocks PROPERTIES ENVIRONMENT "LLAMA_QSA_WHOLE_BLOCKS=1")
    llama_test(test-qsa-census-inc NAME test-qsa-census-inc-phase ARGS 3000 11 phase LABEL mtp)
    llama_test(test-qsa-census-inc NAME test-qsa-census-inc-phase-whole-blocks ARGS 2000 13 phase LABEL mtp)
    set_tests_properties(test-qsa-census-inc-phase-whole-blocks PROPERTIES ENVIRONMENT "LLAMA_QSA_WHOLE_BLOCKS=1")
    # [TAG_QSA_WINDOW_MISALIGNED] the sparse MTP draft after a legacy /slots restore (draft sequence dropped): no
    # abort, the draft runs dense, target logits == LLAMA_MTP_QSA=0; without the restore the draft stays sparse
    llama_build(test-mtp-qsa-restore.cpp)
    # [TAG_QSA_POOLED_F16_MIRROR] the f16 pooled-key mirror through the model graph on a GPU (mirror off vs on + CHECK: full-pool
    # writer, dirty writer, restore, the MTP draft store); not a ctest - needs a Vulkan coopmat1 device, SKIP otherwise
    llama_build(test-qsa-f16-mirror.cpp)
    # [TAG_QSA_SCORE_KREUSE] the QSA_SCORE pooled-key reuse across query tiles, knob off vs on vs on with a tiny workgroup
    # limit (the A2a fallback), bit for bit on a GPU; not a ctest - needs a Vulkan coopmat1 device, SKIP otherwise.
    # --perf: ms per call at the deployed chunk shape. A -DGGML_VULKAN_QSA_KREUSE_NEGCTL=ON build is its negative control.
    llama_build(test-qsa-score-kreuse.cpp)
    # [TAG_QSA_TOPK_NOKEYS] the QSA selection without the key rows, knob off vs on: runs test-backend-ops -o QSA_TOP_K_NOKEYS in
    # both arms and compares the dumped ordered ids byte for byte; not a ctest - needs a Vulkan device, SKIP otherwise.
    # A -DGGML_VULKAN_QSA_TOPK_NOKEYS_NEGCTL=ON build is its negative control.
    llama_build(test-qsa-topk-nokeys.cpp)
    # [TAG_QSA_TOPK_ONEPASS] the single-pass QSA selection, knob off vs on vs on with the gates opened: the ordered ids of every
    # case against the contract reference and byte for byte across the arms, ms per op, fallback counters; not a ctest - needs
    # a Vulkan device, SKIP otherwise. A -DGGML_VULKAN_QSA_TOPK_ONEPASS_NEGCTL=ON build is its negative control.
    llama_build(test-qsa-topk-onepass.cpp)
    # [TAG_MMID_SKIP] the mul_mat_id padding skip (#25483) over the partial-tile MUL_MAT_ID cases (runs test-backend-ops); not a
    # ctest - needs a Vulkan device, SKIP otherwise. A -DGGML_VULKAN_MMID_SKIP_NEGCTL=ON build is its negative control.
    llama_build(test-mmid-skip.cpp)
    # [TAG_HC_TAIL_FUSE] the hc_mix tail (SIGMOID_MUL + MULTI_ADD_SCALE vs the fused hc_tail_mix) on a Vulkan device: dumps hc_mixed
    # over n x sublayer fixtures for a byte comparison of two runs (GGML_VK_HC_TAIL_FUSE=0 vs on, or a
    # -DGGML_VULKAN_HC_TAIL_NEGCTL=ON build with GGML_VK_HC_TAIL_MUTANT=<m>); not a ctest - SKIP without a Vulkan device
    llama_build(test-vk-hc-tail.cpp)
    # [TAG_MMID_SCALE_EPI] MUL_MAT_ID + MUL on the GEMM path, fused (tile-store epilogue) vs the host f32 product of the lone
    # MUL_MAT_ID, bit for bit; not a ctest - needs a Vulkan device, SKIP otherwise
    llama_build(test-mmid-scale-epi.cpp)
    llama_test(test-mtp-qsa-restore LABEL mtp)
    set_tests_properties(test-mtp-qsa-restore PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV}")
    llama_test(test-mtp-qsa-restore NAME test-mtp-qsa-restore-phase LABEL mtp)
    set_tests_properties(test-mtp-qsa-restore-phase PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_MTP_QSA_PHASE=1")
    # [TAG_MULTISLOT] stage 5.1 item 3: LLAMA_QSA_HOMOGENEOUS=1 routes a partial draft history dense beside a deep B
    # (vs the solo restore), graph cache off and K=8 + CHECK=3 (the stale-input oracle)
    llama_test(test-mtp-qsa-restore NAME test-mtp-qsa-restore-homogeneous LABEL mtp)
    set_tests_properties(test-mtp-qsa-restore-homogeneous PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_QSA_HOMOGENEOUS=1")
    llama_test(test-mtp-qsa-restore NAME test-mtp-qsa-restore-homogeneous-gc8 LABEL mtp)
    set_tests_properties(test-mtp-qsa-restore-homogeneous-gc8 PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_QSA_HOMOGENEOUS=1;LLAMA_GRAPH_CACHE=8;LLAMA_GRAPH_CACHE_CHECK=3")
    # [TAG_MULTISLOT] round 2: LLAMA_QSA_HISTORY_DENSE (default on: the plain ctests above run the fallback) - =0 is the
    # a25b663c1 routing (knob-off assertions + the transition / knob-identity children); gc8 = previous-graph vs K=8
    llama_test(test-mtp-qsa-restore NAME test-mtp-qsa-restore-hd0 LABEL mtp)
    set_tests_properties(test-mtp-qsa-restore-hd0 PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_QSA_HISTORY_DENSE=0")
    llama_test(test-mtp-qsa-restore NAME test-mtp-qsa-restore-gc8 LABEL mtp)
    set_tests_properties(test-mtp-qsa-restore-gc8 PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_GRAPH_CACHE=8;LLAMA_GRAPH_CACHE_CHECK=3")
    # [TAG_MULTISLOT] per-seq state is stream-count agnostic: np1 <-> np2 per-stream <-> np2 unified seq restores continue
    # byte-equal; whole-context stays strict; a two-block per-seq blob is rejected; one descriptor per slot size
    llama_build_and_test(test-state-portable.cpp LABEL mtp)
    target_include_directories(test-state-portable PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-state-portable PRIVATE server-context)
    llama_test(test-state-portable NAME test-state-portable-qsa LABEL mtp)
    set_tests_properties(test-state-portable-qsa PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV}")
    # [TAG_DISK_INCR] incremental capture: KV rows unmodified since the last capture taken from it give the full stream
    llama_build_and_test(test-state-incr.cpp LABEL mtp)
    llama_test(test-state-incr NAME test-state-incr-qsa LABEL mtp)
    set_tests_properties(test-state-incr-qsa PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV}")
    # [TAG_CELL_EXT_RESTORE] a per-seq restore gives the indexer cache the live cell ext (M-RoPE x/y + token): target
    # save file (with / without PLE) and the MTP draft memory (flags 0 + the PARTIAL_ONLY rollback form, -qsa)
    llama_build_and_test(test-cell-ext-restore.cpp LABEL mtp)
    llama_test(test-cell-ext-restore NAME test-cell-ext-restore-qsa LABEL mtp)
    set_tests_properties(test-cell-ext-restore-qsa PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV}")
    # [TAG_RESTORE_HARDEN] a damaged per-seq state (truncated / overwritten blob, slot file, ON_DEVICE snapshot) is an error, never
    # an abort or an allocation by a damaged count; a failed restore leaves the sequence empty, the other one untouched
    # (up #27530 / #30514 / #28498 + catalogue 0.4); plain = dense MTP draft (plain KV cache), -qsa = hybrid-idx draft
    llama_build_and_test(test-state-restore-corrupt.cpp LABEL mtp)
    llama_test(test-state-restore-corrupt NAME test-state-restore-corrupt-qsa LABEL mtp)
    set_tests_properties(test-state-restore-corrupt-qsa PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV}")
    llama_build_and_test(test-spec-draft-policy.cpp LABEL mtp) # [TAG_SPEC_DRAFT_POLICY] tput draft length rule + cooldown (v51)
    llama_build_and_test(test-spec-h3-exact.cpp LABEL mtp) # [TAG_G68_H3_FIX] H3 x n_min under rejection sampling: first-token EOG e, not e^2
    # [TAG_GRAPH_CACHE] LLAMA_GRAPH_CACHE off vs K=8 vs K=8 + CHECK: logits / drafts / [qsa-ids] identical, regrow invalidates
    llama_build(test-graph-cache.cpp)
    llama_test(test-graph-cache NAME test-graph-cache LABEL mtp ARGS ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(test-graph-cache PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_QSA_DUMP_IDS=1")
    llama_test(test-graph-cache NAME test-graph-cache-hd0 LABEL mtp ARGS ${CMAKE_BINARY_DIR}) # [TAG_MULTISLOT] round 2: knob off (own stderr dir)
    set_tests_properties(test-graph-cache-hd0 PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_QSA_DUMP_IDS=1;LLAMA_QSA_HISTORY_DENSE=0")
    llama_test(test-graph-cache NAME test-graph-cache-mem LABEL mtp ARGS --mem) # [TAG_GRAPH_CACHE] memory per cached graph at the brain node budget
    set_tests_properties(test-graph-cache-mem PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV}")
    llama_test(test-graph-cache NAME test-graph-cache-split LABEL mtp ARGS --split ${CMAKE_CURRENT_BINARY_DIR}) # [TAG_GRAPH_CACHE] split-only inputs (FAKE + CPU)
    set_tests_properties(test-graph-cache-split PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_QSA_DUMP_IDS=1")
    llama_test(test-graph-cache NAME test-graph-cache-kvonly LABEL mtp ARGS --kvonly ${CMAKE_CURRENT_BINARY_DIR}) # [TAG_GRAPH_CACHE] KV-only MTP catch-up under CHECK=2
    set_tests_properties(test-graph-cache-kvonly PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_QSA_DUMP_IDS=1")
    llama_test(test-graph-cache NAME test-graph-cache-check3 LABEL mtp ARGS --check3 ${CMAKE_CURRENT_BINARY_DIR}) # [TAG_GRAPH_CACHE] stale-input oracle
    set_tests_properties(test-graph-cache-check3 PROPERTIES ENVIRONMENT "${MTP_QSA_TEST_ENV};LLAMA_QSA_DUMP_IDS=1")
    llama_build_and_test(test-qwen4exp-hc-norm.cpp) # [TAG_UP28896] RMS_NORM + MUL adjacency, bit identity on the CPU
    llama_build_and_test(test-vk-mmq-knobs.cpp) # [TAG_MMQ_INT8_KNOBS] GGML_VK_MMQ_INT8_MIN_N / _OPS parsers, CPU only
    llama_build_and_test(test-vk-staging-plan.cpp) # [TAG_VK_READ_CHUNK] chunked sync-read staging plan: byte identity + ring order, CPU only

    set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
    file(MAKE_DIRECTORY "${MODEL_DIR}")

    llama_test(
        test-llama-archs
        NAME test-generate-models
        LABEL main
        ARGS -o "${MODEL_DIR}"
    )
    set_tests_properties(test-generate-models PROPERTIES
        FIXTURES_SETUP generate-models
    )

    # Target model for test-speculative-rejection-sampling
    set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
    file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
    llama_test(
        test-llama-archs
        NAME test-generate-speculative-target
        LABEL main
        ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
    )
    set_tests_properties(
        test-generate-speculative-target
        PROPERTIES FIXTURES_SETUP speculative-model
    )

    # To avoid recreating the model use the fixture exclude any option:
    # -FA "^speculative-model$"
    llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
        -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
    set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

    llama_test(
        test-recurrent-state-rollback
        LABEL main
        ARGS -m "${MODEL_DIR}/qwen35-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback PROPERTIES
        FIXTURES_REQUIRED generate-models
    )

    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-nemotron-h
        LABEL main
        ARGS -m "${MODEL_DIR}/nemotron_h-dense.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-nemotron-h PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
    llama_test(
        test-recurrent-state-rollback
        NAME test-recurrent-state-rollback-dsv4
        LABEL main
        ARGS -m "${MODEL_DIR}/deepseek4-moe.gguf"
    )
    set_tests_properties(test-recurrent-state-rollback-dsv4 PROPERTIES
        FIXTURES_REQUIRED generate-models
    )
endif()

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp)
llama_build_and_test(test-jinja.cpp)
llama_test(test-jinja NAME test-jinja-py ARGS -py LABEL python)
llama_build_and_test(test-chat-auto-parser.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp)
llama_build_and_test(test-chat-bpe.cpp)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-json-serialization.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "tinyllamas/stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "tinyllamas/stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${CMAKE_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

llama_build_and_test(test-thread-safety.cpp ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp)
llama_build_and_test(test-model-resolution.cpp)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp)
endif()
llama_build_and_test(test-backend-ops.cpp)
target_link_libraries(test-backend-ops PRIVATE Threads::Threads) # upstream #31414: explicit thread linkage
llama_build_and_test(test-qsa-frozen.cpp) # [TAG_QSA_FROZEN] llama-qsa-frozen core (capture / replay) + the LLAMA_QSA_INDEXED_SORT chain, CPU
llama_build_and_test(test-qsa-relu-inplace.cpp) # [TAG_QSA_RELU_INPLACE] the indexer score ReLU in place vs out of place: bitwise + allocator bytes, CPU

llama_build_and_test(test-model-load-cancel.cpp LABEL "model")
llama_build_and_test(test-autorelease.cpp       LABEL "model")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model")

# Test for state restore with fragmented KV cache
# Requires a model, uses same args pattern as test-thread-safety
llama_build_and_test(test-state-restore-fragmented.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-state-restore-fragmented PROPERTIES FIXTURES_REQUIRED test-download-model)

# Test state save/load functionality
llama_build_and_test(test-save-load-state.cpp LABEL "model" ARGS -m "${MODEL_DEST}")
set_tests_properties(test-save-load-state PROPERTIES FIXTURES_REQUIRED test-download-model)

if (APPLE)
    llama_build(test-rset-release.cpp)
endif()

if (NOT GGML_BACKEND_DL)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp)
    llama_build_and_test(test-quantize-fns.cpp)
    llama_build_and_test(test-quantize-perf.cpp)
    llama_build_and_test(test-rope.cpp)
    llama_build_and_test(test-col2im-1d.cpp)
endif()

# libmtmd
set(LLAMA_TEST_NAME test-mtmd-c-api)
llama_build_and_test(test-mtmd-c-api.c)
target_link_libraries(${LLAMA_TEST_NAME} PRIVATE mtmd)
unset(LLAMA_TEST_NAME)

llama_build_and_test(test-mtmd-impl.cpp)
target_link_libraries(test-mtmd-impl PRIVATE mtmd)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data LABEL "model")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp LABEL "model")
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

# [TAG_RAD1_CATALOG] Deliberately standalone, including for the synthetic CTest.
add_executable(test-rad1 test-rad1.cpp rad1-catalog.cpp)
target_compile_features(test-rad1 PRIVATE cxx_std_17)
llama_test(test-rad1)

# [TAG_RAD1_LOADER] Exercise the public C API and the model loader.
add_executable(test-rad1-loader test-rad1-loader.cpp)
target_link_libraries(test-rad1-loader PRIVATE llama llama-common)
target_compile_features(test-rad1-loader PRIVATE cxx_std_17)
llama_test(test-rad1-loader)

# [TAG_RAD1_TEXT] Plain-text BPE probes. The CTest uses synthetic vocabularies.
add_executable(test-rad1-text test-rad1-text.cpp rad1-catalog.cpp rad1-text.cpp
    rad1-text/tokenizer.cpp rad1-text/tokenizer_bpe.cpp rad1-text/tokenizer_nfc.cpp
    rad1-text/tokenizer_regex.cpp rad1-text/tokenizer_ucd.cpp
    rad1-text/unicode_norm.cpp rad1-text/unicode_norm_data.cpp)
target_compile_features(test-rad1-text PRIVATE cxx_std_17)
llama_test(test-rad1-text)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # [TAG_RAD1_CPU] Test-only single-node graphs require the built-in CPU backend.
    if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
        # [TAG_RAD1_BLOCKS] The block probes also have weight-free CTests.
        foreach(model IN ITEMS qwen38 mistral5 flashnext mistral5-blocks)
            set(probe test-rad1-${model})
            add_executable(${probe} ${probe}.cpp rad1-${model}.cpp rad1-catalog.cpp)
            if (model STREQUAL "flashnext")
                target_sources(${probe} PRIVATE rad1-qwen38.cpp)
            endif()
            target_compile_features(${probe} PRIVATE cxx_std_17)
            target_link_libraries(${probe} PRIVATE ggml ggml-cpu)
            if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
                target_compile_options(${probe} PRIVATE -ffp-contract=off)
            endif()
            llama_test(${probe})
        endforeach()

        # [TAG_RAD1_MX4] The CTest uses synthetic planes and the CPU only.
        # The HIP binary is an explicit build target and requires --gpu to open a device.
        # [TAG_RAD1_EXPERT] Run the complete selected expert with the same backends.
        foreach(probe IN ITEMS test-rad1-ggml test-rad1-ggml-hip test-rad1-ggml-expert test-rad1-ggml-expert-hip)
            string(REGEX REPLACE "-hip$" "" probe_source "${probe}")
            if (probe MATCHES "-hip$")
                if (NOT TARGET ggml-hip)
                    continue()
                endif()
                add_executable(${probe} EXCLUDE_FROM_ALL ${probe_source}.cpp)
                target_compile_definitions(${probe} PRIVATE RAD1_M5_HIP)
                target_link_libraries(${probe} PRIVATE ggml-hip)
            else()
                add_executable(${probe} ${probe_source}.cpp)
                llama_test(${probe})
            endif()
            target_sources(${probe} PRIVATE rad1-mistral5-blocks.cpp rad1-catalog.cpp)
            target_compile_features(${probe} PRIVATE cxx_std_17)
            target_compile_definitions(${probe} PRIVATE RAD1_M5_GPU RAD1_M5_GGML)
            target_link_libraries(${probe} PRIVATE ggml-base ggml-cpu)
            if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
                target_compile_options(${probe} PRIVATE -ffp-contract=off)
            endif()
        endforeach()
    endif()

    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp)

    # [TAG_GRAPH_CACHE] ggml_backend_sched_take / _restore snapshots + buffer generation
    llama_build_and_test(test-sched-snapshot.cpp)

    # ggml_permute keeps 64-bit ne / byte strides (upstream #29227); metadata only, no_alloc
    llama_build_and_test(test-permute-large-stride.cpp)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()
