# Collect GCC garbage more often while compiling the large Vulkan source.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL "/app" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    cmake_language(DEFER CALL set_property SOURCE /app/ggml/src/ggml-vulkan/ggml-vulkan.cpp
        DIRECTORY /app/ggml/src/ggml-vulkan APPEND PROPERTY COMPILE_OPTIONS
        "--param=ggc-min-expand=3" "--param=ggc-min-heapsize=8192")
endif()
