# [TAG_RAD1_DIRECT] Add the same local driver to either source tree without
# editing the donor engine. The architecture plugins bind the full exported
# API of the executable at dlopen time (see core/CMakeLists.txt).
function(s1_rad1_add_driver)
    if(NOT TARGET rad_core OR NOT TARGET libhalo OR NOT TARGET libgeneric)
        message(FATAL_ERROR "The RAD1 direct driver needs the gfx1151 build")
    endif()
    # [TAG_RAD1_TARGETS] Only --targets prepares this checked private copy.
    set(driver "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/driver.cpp")
    if(EXISTS "${CMAKE_SOURCE_DIR}/s1-direct/driver.cpp")
        set(driver "${CMAKE_SOURCE_DIR}/s1-direct/driver.cpp")
    endif()
    add_executable(llama-rad1-direct "${driver}")
    target_compile_features(llama-rad1-direct PRIVATE cxx_std_20)
    target_link_libraries(llama-rad1-direct PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
    set_target_properties(llama-rad1-direct PROPERTIES ENABLE_EXPORTS ON
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_dependencies(llama-rad1-direct libhalo libgeneric libavx libref spechub
        mistrallarge5 qwen4exp_fp8 museglimmer deepseek41 hyv4flash)

    if(TARGET libr3d)
        # [TAG_RAD1_TARGETS] Offline TP1 test only. Skip kernel instantiation
        # without modifying the engine or the measured executables.
        add_executable(test-rad1-declare EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/test-model-graph.cpp")
        target_compile_features(test-rad1-declare PRIVATE cxx_std_20)
        target_link_libraries(test-rad1-declare PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
        target_link_options(test-rad1-declare PRIVATE "LINKER:--wrap=_ZN3rad7Builder6finishEv")
        set_target_properties(test-rad1-declare PROPERTIES ENABLE_EXPORTS ON
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    endif()
endfunction()

cmake_language(DEFER CALL s1_rad1_add_driver)
