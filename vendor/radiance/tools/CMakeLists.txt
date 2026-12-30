# tools/ -- rad-info, rad-convert, rad-kbench, rad-tune, rad-yaml, and the smaller checkers below.
#
# rad_add_tool tools link rad_core: rad-convert, rad-kbench and rad-tune are the engine's startup
# with a different last step, loading the same plugins in the same hierarchy and running the same
# declare phase (spec §4.4, §15, §17), so they resolve kernels exactly as the engine does.
#
# iface.cpp is the seam onto core/plugin and core/build and the flag parsing every tool shares,
# opshapes.cpp the operand sizing shared by rad-kbench and rad-tune, kfixture.cpp the recorded
# kernel fixture and its input draw, and kbench_core.cpp rad-kbench's rules (comparison,
# tolerances, keys, the reference cache). Built once as a static library so the tools and tests
# sharing them do not recompile them per target.
add_library(rad_tool_shared STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/iface.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/opshapes.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/kfixture.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/kbench_core.cpp)
target_link_libraries(rad_tool_shared PUBLIC rad_core)
target_include_directories(rad_tool_shared PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/core
  ${CMAKE_SOURCE_DIR}/abi)

function(rad_add_tool name src)
  add_executable(${name} ${src})
  # WHOLE_ARCHIVE: a host that dlopens a plugin must present the whole plugin-facing ABI, declare
  # and run phase alike. A plain archive link drops objects the tool does not reference (e.g.
  # rad-convert never calls rad_issue), and the architecture plugin then fails to load.
  target_link_libraries(${name} PRIVATE rad_tool_shared "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
  # No home definition here: rad_abi carries RAD_DEFAULT_HOME to the engine and tools alike, and
  # iface.cpp's rad_home() reads it, so there is one default home.
  #
  # ENABLE_EXPORTS is required: the host implements the declare-phase C ABI (rad_decl_weight,
  # rad_decl_op, rad_declare_logits, ...) and an architecture plugin binds to it at dlopen. Kernel
  # plugins only export, so rad-schemas and r4d_selftest do not need it.
  set_target_properties(${name} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    ENABLE_EXPORTS ON
    LINK_LIBRARY_OVERRIDE_rad_core WHOLE_ARCHIVE)
endfunction()

rad_add_tool(rad-info     rad_info.cpp)

# The tokeniser's independent reference encoder (tokref.h), which core/text's pre-tokeniser is
# checked against. A library because tests/tokenizer_test uses it too; core/ does not link it.
add_library(rad_tokref STATIC ${CMAKE_CURRENT_SOURCE_DIR}/tokref.cpp)
target_link_libraries(rad_tokref PUBLIC rad_core)
target_include_directories(rad_tokref PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/core)

# rad-tokcheck needs neither plugins nor the declare phase, so it links the core plainly.
add_executable(rad-tokcheck rad_tokcheck.cpp)
target_link_libraries(rad-tokcheck PRIVATE rad_tokref rad_tool_shared rad_core)
set_target_properties(rad-tokcheck PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# rad-yaml writes a command line as the YAML configuration; it parses flags and nothing else.
add_executable(rad-yaml rad_yaml.cpp)
target_link_libraries(rad-yaml PRIVATE rad_core)
set_target_properties(rad-yaml PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# rad-schemas links no core: it dlopens plugins and reads their static schema tables, so it works on
# a plugin the engine cannot load.
add_executable(rad-schemas rad_schemas.cpp)
target_link_libraries(rad-schemas PRIVATE rad_abi ${CMAKE_DL_LIBS})
set_target_properties(rad-schemas PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
rad_add_tool(rad-convert  rad_convert.cpp)
target_sources(rad-convert PRIVATE rad_add_vision.cpp rad_decision_meta.cpp)
# Optional OpenMP across weights and within a large one.
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(rad-convert PRIVATE OpenMP::OpenMP_CXX)
else()
  message(STATUS "rad-convert: no OpenMP -- conversion will run single-threaded")
endif()
# rad-sidecar: a container's plain weights quantised into a small sidecar container that the engine serves in
# their place (the `weight-sidecar` setting); the quantisers rad-convert runs.
rad_add_tool(rad-sidecar  rad_sidecar.cpp)
if(OpenMP_CXX_FOUND)
  target_link_libraries(rad-sidecar PRIVATE OpenMP::OpenMP_CXX)
endif()
rad_add_tool(rad-kbench    rad_kbench.cpp)
# The timing pass (--bench): the only part of rad-kbench that needs the device layer's internals.
target_sources(rad-kbench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/kbench_timer.cpp)
rad_add_tool(rad-tune     rad_tune.cpp)

# GBNF mask engine acceptance run: tests/gbnf_test.cpp's differential and latency suite against a
# real tokenizer.json and chat template. It loads no plugin, and is not installed because it
# compiles in test code (tests/gbnf_oracle.cpp, upstream's candidate walk) as its oracle.
if(RAD_BUILD_TESTS)
  # Shared GBNF oracle (upstream candidate walk) compiled once for rad-gbnf-check, sample_test, gbnf_test.
  add_library(rad_test_gbnf_oracle STATIC ${CMAKE_SOURCE_DIR}/tests/gbnf_oracle.cpp)
  target_link_libraries(rad_test_gbnf_oracle PUBLIC rad_core)
  target_include_directories(rad_test_gbnf_oracle PUBLIC ${CMAKE_SOURCE_DIR}/tests)

  add_executable(rad-gbnf-check rad_gbnf_check.cpp)
  target_link_libraries(rad-gbnf-check PRIVATE rad_test_gbnf_oracle rad_tool_shared rad_core)
  set_target_properties(rad-gbnf-check PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()

# rad-pdf reads one PDF for the server's document parts, in a process of its own
# (core/server/documents.h). It links pdfium and nothing of the engine; without RAD_PDFIUM_DIR it
# is not built and the server refuses PDF parts. The installed copy finds the libpdfium.so
# installed beside it, whose licence files go with it.
if(RAD_PDFIUM_FOUND)
  add_executable(rad-pdf rad_pdf.cpp)
  target_include_directories(rad-pdf PRIVATE ${RAD_PDFIUM_INCLUDE})
  target_link_libraries(rad-pdf PRIVATE ${RAD_PDFIUM_LIB})
  get_filename_component(rad_pdfium_libdir ${RAD_PDFIUM_LIB} DIRECTORY)
  set_target_properties(rad-pdf PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
                                           BUILD_RPATH ${rad_pdfium_libdir}
                                           INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
  install(TARGETS rad-pdf RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(FILES ${RAD_PDFIUM_LIB} DESTINATION ${CMAKE_INSTALL_LIBDIR})
  if(EXISTS ${RAD_PDFIUM_DIR}/licenses)
    install(DIRECTORY ${RAD_PDFIUM_DIR}/licenses/ DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/radiance/pdfium)
  endif()
endif()

# rad-schemas matters most in an installed prefix: it needs only the four exports every kernel
# plugin has, so it can debug an out-of-tree plugin the engine cannot load.
install(TARGETS rad-info rad-convert rad-sidecar rad-kbench rad-tune rad-schemas rad-tokcheck rad-yaml
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# rad-chatparse: the reply parser's acceptance run against a checkpoint's real tokenizer and chat
# template, compared with the legacy parser in tests/legacy/. It shares that parser and the
# differential harness with tests/chatparse_test, so it is built only with the tests.
if(RAD_BUILD_TESTS)
  # Compile the legacy reply parser once and share the objects between rad-chatparse and rad_legacy_toolparse.
  add_library(rad_legacy_toolparse_objs OBJECT
              ${CMAKE_SOURCE_DIR}/tests/legacy/toolparse_legacy.cpp
              ${CMAKE_SOURCE_DIR}/tests/legacy/chatdiff.cpp)
  target_link_libraries(rad_legacy_toolparse_objs PRIVATE rad_vendor_llama rad_json rad_abi)
  target_include_directories(rad_legacy_toolparse_objs PRIVATE
                             ${CMAKE_SOURCE_DIR}/tests/legacy
                             ${CMAKE_SOURCE_DIR}/core
                             ${CMAKE_SOURCE_DIR}/abi
                             ${CMAKE_SOURCE_DIR}/vendor
                             ${CMAKE_BINARY_DIR}/rad_include)

  add_executable(rad-chatparse rad_chatparse.cpp chatparse_serve.cpp
                               $<TARGET_OBJECTS:rad_legacy_toolparse_objs>)
  target_link_libraries(rad-chatparse PRIVATE rad_tool_shared "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>")
  target_include_directories(rad-chatparse PRIVATE ${CMAKE_SOURCE_DIR}/tests/legacy)
  set_target_properties(rad-chatparse PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
                                                 ENABLE_EXPORTS ON
                                                 LINK_LIBRARY_OVERRIDE_rad_core WHOLE_ARCHIVE)
endif()
