# [TAG_RAD1_DIRECT] Add the same local driver to either source tree without
# editing the donor engine. The architecture plugins bind the full exported
# API of the executable at dlopen time (see core/CMakeLists.txt).
function(s1_rad1_add_driver)
    if(NOT TARGET rad_core OR NOT TARGET libhalo OR NOT TARGET libgeneric)
        message(FATAL_ERROR "The RAD1 direct driver needs the gfx1151 build")
    endif()
    add_executable(llama-rad1-direct "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/driver.cpp")
    target_compile_features(llama-rad1-direct PRIVATE cxx_std_20)
    target_link_libraries(llama-rad1-direct PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
    set_target_properties(llama-rad1-direct PROPERTIES ENABLE_EXPORTS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_dependencies(llama-rad1-direct libhalo libgeneric libavx libref spechub
        mistrallarge5 qwen4exp_fp8 museglimmer deepseek41 hyv4flash)
endfunction()

cmake_language(DEFER CALL s1_rad1_add_driver)
