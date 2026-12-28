# Test-only replacement for the networked Shaderc ExternalProject.
# The shared library and the official, unmodified headers have the same version.
function(ggml_vk_add_shaderc)
    add_library(ggml-vulkan::shaderc SHARED IMPORTED)
    set_target_properties(ggml-vulkan::shaderc PROPERTIES
        IMPORTED_LOCATION "/usr/lib/x86_64-linux-gnu/libshaderc.so.1"
        INTERFACE_INCLUDE_DIRECTORIES "/shaderc/usr/include")
endfunction()
