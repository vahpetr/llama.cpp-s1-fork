# One static library. The engine is monolithic on purpose (spec §head): substitution happens at the
# plugin boundary, so .so seams inside it buy nothing.
#
# Sources are globbed per subdirectory with CONFIGURE_DEPENDS. Re-run cmake if a new file does not
# appear.
set(RAD_CORE_DIRS util device plugin build runtime mem sched place sample text server format mm diag gen
                  lora kvstream fleet)

set(RAD_CORE_SRC "")
foreach(d ${RAD_CORE_DIRS})
  file(GLOB_RECURSE _s CONFIGURE_DEPENDS
       ${CMAKE_CURRENT_SOURCE_DIR}/${d}/*.cpp
       ${CMAKE_CURRENT_SOURCE_DIR}/${d}/*.c)
  list(APPEND RAD_CORE_SRC ${_s})
endforeach()
# The top level minus main.cpp, which belongs to the `radiance` executable. Every architecture plugin
# host links the archive whole (tools/CMakeLists.txt), so a main() inside it would collide with each
# tool's own.
file(GLOB _top CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
list(REMOVE_ITEM _top ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)
list(APPEND RAD_CORE_SRC ${_top})
# llama.cpp's block layouts as affine planes, shared with libquant's `ggml` quantiser, so a GGUF's
# blocks import as the same planes that quantiser writes (format/checkpoint.cpp). Compiled from
# libquant's own sources: the plugin stays buildable out of tree, and both read one definition.
list(APPEND RAD_CORE_SRC ${CMAKE_SOURCE_DIR}/libquant/lq_ggml_planes.cpp
                         ${CMAKE_SOURCE_DIR}/libquant/lq_ggml_dequant.cpp
                         ${CMAKE_SOURCE_DIR}/libquant/lq_ggml_tables.cpp)

# util/simd_kernels.cpp compiled once per ISA level, like libavx: the shipped binary runs on
# machines it was not built on, so the level is picked at runtime (util/simd.cpp, baseline) and
# no object outside these may carry a -m flag. The kernels plus the dispatcher form their own
# small library rather than objects inside rad_core, because a no-core test compiles the
# tokenizer translation units directly and still needs them. Off x86-64 only the scalar level
# is built and the dispatcher never selects another.
list(REMOVE_ITEM RAD_CORE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/util/simd.cpp
                              ${CMAKE_CURRENT_SOURCE_DIR}/util/simd_kernels.cpp
                              ${CMAKE_CURRENT_SOURCE_DIR}/util/json.cpp)
add_library(rad_core STATIC ${RAD_CORE_SRC})
target_link_libraries(rad_core PUBLIC rad_abi ${CMAKE_DL_LIBS} Threads::Threads)
target_precompile_headers(rad_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:<algorithm>>
  $<$<COMPILE_LANGUAGE:CXX>:<atomic>>
  $<$<COMPILE_LANGUAGE:CXX>:<cmath>>
  $<$<COMPILE_LANGUAGE:CXX>:<cstdint>>
  $<$<COMPILE_LANGUAGE:CXX>:<cstdio>>
  $<$<COMPILE_LANGUAGE:CXX>:<cstring>>
  $<$<COMPILE_LANGUAGE:CXX>:<functional>>
  $<$<COMPILE_LANGUAGE:CXX>:<map>>
  $<$<COMPILE_LANGUAGE:CXX>:<memory>>
  $<$<COMPILE_LANGUAGE:CXX>:<mutex>>
  $<$<COMPILE_LANGUAGE:CXX>:<string>>
  $<$<COMPILE_LANGUAGE:CXX>:<string_view>>
  $<$<COMPILE_LANGUAGE:CXX>:<unordered_map>>
  $<$<COMPILE_LANGUAGE:CXX>:<vector>>)
# Hash request identities without retaining authorization headers or cookies.
find_package(OpenSSL QUIET COMPONENTS Crypto)
if(TARGET OpenSSL::Crypto)
  target_link_libraries(rad_core PUBLIC OpenSSL::Crypto)
  target_compile_definitions(rad_core PUBLIC RAD_HAVE_VISION_DIGEST=1)
endif()

add_library(rad_simd STATIC ${CMAKE_CURRENT_SOURCE_DIR}/util/simd.cpp)
target_include_directories(rad_simd PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
                                           ${CMAKE_SOURCE_DIR}/abi)
set_property(TARGET rad_simd PROPERTY POSITION_INDEPENDENT_CODE ON)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  target_compile_definitions(rad_simd PRIVATE RAD_SIMD_HAVE_X86_LEVELS=1)
endif()
include(${CMAKE_SOURCE_DIR}/cmake/RadSimdLevels.cmake)
rad_simd_level_objects(rad_simd ${CMAKE_CURRENT_SOURCE_DIR}/util/simd_kernels.cpp RAD_SIMD_OBJS
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/abi)
target_sources(rad_simd PRIVATE ${RAD_SIMD_OBJS})
target_link_libraries(rad_core PUBLIC rad_simd)

# The ordered JSON DOM (util/json.h), its own small library for the same reason rad_simd is:
# the no-core test that compiles server/tokenizer units directly still needs it, and the
# vendor chat lift links it without linking the core. yyjson stays an implementation detail
# of util/json.cpp, so the link is private.
add_library(rad_json STATIC ${CMAKE_CURRENT_SOURCE_DIR}/util/json.cpp)
target_include_directories(rad_json PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
                                           ${CMAKE_SOURCE_DIR}/abi)
set_property(TARGET rad_json PROPERTY POSITION_INDEPENDENT_CODE ON)
target_link_libraries(rad_json PRIVATE rad_vendor_yyjson rad_simd)
target_link_libraries(rad_core PUBLIC rad_json)
target_compile_definitions(rad_core PUBLIC RAD_VERSION="${PROJECT_VERSION}")
target_include_directories(rad_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/abi
  ${CMAKE_SOURCE_DIR}/vendor)
target_include_directories(rad_core PRIVATE ${CMAKE_SOURCE_DIR}/libquant)

if(TARGET rad_vendor)
  target_link_libraries(rad_core PUBLIC rad_vendor)
endif()

if(RAD_FFMPEG_FOUND)
  target_compile_definitions(rad_core PRIVATE RAD_HAVE_FFMPEG=1)
  target_link_libraries(rad_core PUBLIC PkgConfig::RAD_FFMPEG)
endif()

if(RAD_HIP_FOUND)
  target_compile_definitions(rad_core PUBLIC RAD_HAVE_HIP=1)
  target_link_libraries(rad_core PUBLIC ${RAD_HIP_RUNTIME} ${RAD_HSA_RUNTIME})
  if(RAD_HIP_RPATH)
    # Run the ROCm the tree was built against. The HIP driver reports the runtime's directory as an
    # implicit link directory, so CMake writes no RPATH for it and the loader cache would pick the
    # system's libamdhip64.so.7. A linker flag instead of CMake's RPATH, because install rewrites the
    # latter and, next to ROCm 10 clang's entry, leaves an empty element (the current directory).
    get_filename_component(RAD_HIP_LIBDIR "${RAD_HIP_RUNTIME}" DIRECTORY)
    target_link_options(rad_core INTERFACE "LINKER:-rpath,${RAD_HIP_LIBDIR}")
  endif()
  # AQL backend kernels: the copies and fills behind rad_memcpy_async and rad_memset_async.
  set(RAD_CORE_HIP_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/device/aql_blit.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/sched/advance.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/wtab.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/xprefetch.hip
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/cputail.hip)
  target_sources(rad_core PRIVATE ${RAD_CORE_HIP_SRCS})
  set_source_files_properties(${RAD_CORE_HIP_SRCS} PROPERTIES
    LANGUAGE HIP
    SKIP_PRECOMPILE_HEADERS ON)
  # Core kernels are built for every AMD GPU family, not only RAD_GPU_TARGETS: every copy and fill
  # runs them, so without a code object the engine cannot start on a card even when a third-party
  # kernel plugin supports it. The loader prefers the exact chip when both exist
  # (core/device/aql_code.cpp).
  set(RAD_CORE_GPU_TARGETS ${RAD_GPU_TARGETS}
      gfx9-generic gfx9-4-generic gfx10-1-generic gfx10-3-generic gfx11-generic gfx12-generic)
  list(FILTER RAD_CORE_GPU_TARGETS EXCLUDE REGEX "^gfx115[0-9]$")
  list(REMOVE_DUPLICATES RAD_CORE_GPU_TARGETS)
  set_target_properties(rad_core PROPERTIES HIP_ARCHITECTURES "${RAD_CORE_GPU_TARGETS}")
  rad_hip_repeatable(rad_core)
  rad_hip_uncompressed(rad_core)
  # Executables linking the core export the HIP entry points the backend defines, so a dlopen'ed
  # kernel plugin binds to them instead of real HIP (which does not own the queues). aql.cpp checks
  # this at startup and refuses to run without it.
  foreach(sym hipLaunchKernel hipMemcpy2DAsync hipMemcpyAsync hipMemsetAsync hipMemset hipStreamSynchronize
              hipEventRecord hipStreamWaitEvent hipGetLastError hipPeekAtLastError
              __hipRegisterFatBinary __hipRegisterFunction __hipUnregisterFatBinary
              __hipRegisterVar __hipRegisterManagedVar __hipRegisterSurface __hipRegisterTexture)
    target_link_options(rad_core INTERFACE "LINKER:--export-dynamic-symbol=${sym}")
  endforeach()
endif()

# The engine binary. core/main.cpp is owned by the engine component.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)
  add_executable(radiance main.cpp)
  target_link_libraries(radiance PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
  # ENABLE_EXPORTS: the architecture plugin binds the declare-phase C ABI back to this binary at
  # dlopen (tools/CMakeLists.txt).
  set_target_properties(radiance PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    ENABLE_EXPORTS ON)
  # Installed beside the tools. RUNTIME rather than a bare DESTINATION, so the rule that carries
  # the executable also carries ENABLE_EXPORTS.
  install(TARGETS radiance RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# The plugin layer's test plugins (.so files, so they need their own CMakeLists).
#
# RAD_PLUGIN_INSTALL=OFF for this subtree only. rad_add_plugin normally installs what it builds,
# but these plugins exist only for tests and must never be selectable from a real prefix.
if(RAD_BUILD_TESTS)
  set(RAD_PLUGIN_INSTALL OFF)
  add_subdirectory(plugin)
endif()
