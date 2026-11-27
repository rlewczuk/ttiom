# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.22)

project(ttiom
    VERSION 0.0.1
    DESCRIPTION "Inference engine for DeepSeek-V4.1-Flash on a Tenstorrent Blackhole card and a Zen 5 CPU"
    LANGUAGES CXX C
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(${PROJECT_SOURCE_DIR}/cmake/TtiomOptions.cmake)
include(${PROJECT_SOURCE_DIR}/cmake/TtiomTest.cmake)
include(${PROJECT_SOURCE_DIR}/cmake/TtiomOps.cmake)

find_package(tt-nn CONFIG REQUIRED)
if(NOT TARGET TT::Metalium OR NOT TARGET TTNN::TTNN)
    message(FATAL_ERROR
            "TTNN SDK is missing required TT::Metalium or TTNN::TTNN targets")
endif()

find_package(nlohmann_json 3.11 CONFIG REQUIRED)
find_package(OpenSSL 3.0 REQUIRED)

add_library(libttiom STATIC
        src/ttiom.cpp
        include/ttiom/ttiom.hpp
        src/dense/cpu_mask.cpp
        src/dense/cpu_mask.hpp
        src/dense/device.cpp
        src/dense/dram_sharded.cpp
        src/dense/dram_sharded.hpp
        include/ttiom/dense/device.hpp
        include/ttiom/dense/layer_stack.hpp
        include/ttiom/dense/memory_report.hpp
        src/dense/eager_mode.cpp
        src/dense/eager_mode.hpp
        src/dense/embedding.cpp
        src/dense/embedding.hpp
        src/dense/hc.cpp
        src/dense/hc.hpp
        include/ttiom/dense/step.hpp
        src/dense/kv_state.cpp
        src/dense/kv_state.hpp
        src/dense/kv_io.cpp
        src/dense/kv_io.hpp
        src/dense/kv_write.cpp
        src/dense/kv_write.hpp
        src/dense/layer_table.cpp
        src/dense/layer_table.hpp
        src/dense/model_args.cpp
        src/dense/model_args.hpp
        src/dense/ring_copy.cpp
        src/dense/ring_copy.hpp
        src/dense/routing.cpp
        src/dense/routing.hpp
        src/dense/sampling.cpp
        src/dense/sampling.hpp
        src/dense/step_tables.cpp
        src/dense/step_tables.hpp
        src/dense/weights.cpp
        src/dense/weights.hpp
        src/dense/buffers.cpp
        src/dense/buffers.hpp
        src/dense/layer_stack.cpp
        src/dense/memory_report.cpp
        src/dense/memory_report.hpp
        src/dense/points.hpp
        src/dense/testing.hpp
        src/dense/trace.cpp
        src/dense/trace.hpp
        src/dense/stages/stage.hpp
        src/dense/stages/compute_config.hpp
        src/dense/stages/identity.cpp
        src/dense/stages/identity.hpp
        src/dense/stages/layer_stages.hpp
        src/dense/stages/ffn_add.cpp
        src/dense/stages/ffn_hc_post.cpp
        src/dense/stages/hc_attn.cpp
        src/dense/stages/hc_shared.cpp
        src/dense/stages/hc_shared.hpp
        src/dense/stages/attention.cpp
        src/dense/stages/attention/common.hpp
        src/dense/stages/attention/compressor.cpp
        src/dense/stages/attention/compressor.hpp
        src/dense/stages/attention/candidates.cpp
        src/dense/stages/attention/candidates.hpp
        src/dense/stages/attention/indexer.cpp
        src/dense/stages/attention/indexer.hpp
        src/dense/stages/attention/index_list.cpp
        src/dense/stages/attention/index_list.hpp
        src/dense/stages/attention/rope.cpp
        src/dense/stages/attention/output.cpp
        src/dense/stages/attention/output.hpp
        src/dense/stages/attention/rope.hpp
        src/ttnn_compat/gather.hpp
        src/ttnn_compat/indexer_ops.hpp
        src/ttnn_compat/scatter.hpp
        src/dense/stages/hc_ffn.cpp
        src/dense/stages/router.cpp
        src/dense/stages/shared_expert.cpp
        src/dense/stages/head.cpp
        include/ttiom/engram/engram.hpp
        include/ttiom/engram/lookup.hpp
        include/ttiom/perf/breakdown.hpp
        src/engram/dequant.cpp
        src/engram/hash_tables.cpp
        src/engram/hasher.cpp
        src/engram/lookup.cpp
        src/engram/row_reader.cpp
        src/engram/stage.cpp
        src/engram/stage.hpp
        src/engram/testing.hpp
        src/engram/testing_lookup.hpp
)

set_target_properties(libttiom PROPERTIES
    OUTPUT_NAME ttiom
)

target_include_directories(libttiom
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(libttiom
    PUBLIC
        TT::Metalium
        TTNN::TTNN
        nlohmann_json::nlohmann_json
        ttiom_protocol
)

# The engine compiles grammars and masks sampling (src/engine/); no public header includes ttiom/grammar/.
target_link_libraries(libttiom PRIVATE ttiom_grammar)

add_subdirectory(src/cache)
add_subdirectory(src/devexp)
add_subdirectory(src/engine)
add_subdirectory(src/host)
add_subdirectory(src/hostcache)
add_subdirectory(src/loader)
add_subdirectory(src/moe)
add_subdirectory(src/placement)
add_subdirectory(src/grammar)
add_subdirectory(src/prompt_cache)
add_subdirectory(src/protocol)
add_subdirectory(src/chat)
add_subdirectory(src/reader)
add_subdirectory(src/server)
add_subdirectory(src/tokenizer)
add_subdirectory(src/ops/rounding)
add_subdirectory(src/ops/row_write)
add_subdirectory(src/ops/tile_row_write)
add_subdirectory(src/ops/sinkhorn)
add_subdirectory(src/ops/hc_post)
add_subdirectory(src/ops/hc_mixes)
add_subdirectory(src/ops/hc_pre)
add_subdirectory(src/ops/index_candidates)
add_subdirectory(src/ops/block_norm)
add_subdirectory(src/ops/index_list)
add_subdirectory(src/ops/mxfp4_matmul)

add_executable(ttiom
        app/main.cpp
)

# src/ for the internal engine/build_info.hpp, dense/cpu_mask.hpp and reader/calibration.hpp.
target_include_directories(ttiom
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom
    PRIVATE
        libttiom
)

# build/ttiom-server, the OpenAI-compatible server (003-SERVER): ttiom_server only, never libttiom.
add_executable(ttiom-server
        app/server_main.cpp
)

target_link_libraries(ttiom-server
    PRIVATE
        ttiom_server
)

include(CTest)
if(BUILD_TESTING)
  find_package(doctest CONFIG QUIET)
  if(NOT doctest_FOUND)
    message(FATAL_ERROR
            "doctest was not found. On Ubuntu, install it with:\n"
            "  sudo apt update && sudo apt install doctest-dev\n"
            "Then rerun CMake."
        )
  endif()

  add_subdirectory(test/support)
  add_subdirectory(test)
endif()
