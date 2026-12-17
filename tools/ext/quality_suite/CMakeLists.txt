# SPDX-License-Identifier: MIT
# Part of the Basalt-derived quality suite; see LICENSE-basalt.
# llama-qsuite: the projector of the quality suite (tools/ext/quality_suite). Built only with LLAMA_EXT_TOOLS=ON.

set(TARGET llama-qsuite)
add_executable(${TARGET} llama-qsuite.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_definitions(${TARGET} PRIVATE LLAMA_EXT_TOOLS)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
