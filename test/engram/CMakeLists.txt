# SPDX-License-Identifier: Apache-2.0

# engram_device: EngramStage's default device cases on one once-opened LayerStack of layers {1, 14} (fixture.hpp);
# engram_full: the Device add checks over the rest of dense-fast, opt-in.

add_library(ttiom_engram_test_support STATIC
        add_checks.cpp
        add_checks.hpp
        fixture.cpp
        fixture.hpp
        golden_source.cpp
        golden_source.hpp
        reads_only_source.hpp
        stamp_moe_hook.hpp
        switch_source.hpp
)

target_include_directories(ttiom_engram_test_support
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom_engram_test_support
    PUBLIC
        ttiom_dense_test_support
)

add_executable(test_engram_add
        test_add.cpp
)

target_link_libraries(test_engram_add
    PRIVATE
        ttiom_engram_test_support
)

# test/CMakeLists.txt finds uv only after this directory; the loader fixtures need it.
find_program(UV_EXECUTABLE uv)

# Exits 77 before any case while $TTIOM_MODEL_DIR holds no manifest.json. One LayerStack::open of layers {1, 14},
# shared by every case: 14.1 s quiet (open 4.8 s, every case <= 2.4 s, the read-issue case 0.09 s), counted in the
# device label's recorded exception (docs/TESTING_MANUAL.md § Recorded exceptions). The read-issue case opens the
# loader's synthetic Engram File, so it is compiled only where loader_fixtures is registered (cached: 0.02 s).
ttiom_add_test(NAME engram_device COMMAND test_engram_add LABEL device NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)
if(UV_EXECUTABLE)
  target_compile_definitions(test_engram_add
      PRIVATE
          TTIOM_LOADER_FIXTURES="${PROJECT_BINARY_DIR}/test/loader/fixtures"
  )
  set_tests_properties(engram_device PROPERTIES FIXTURES_REQUIRED loader_fixtures)
endif()

add_executable(test_engram_add_full
        test_add_full.cpp
)

target_link_libraries(test_engram_add_full
    PRIVATE
        ttiom_engram_test_support
)

# The Device add checks over every dense_fast() schedule of s2 and c1, layers 1 and 14 (31.4 s quiet, load 3.3); writes nothing
# to disk.
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^engram_full$'
ttiom_add_test(NAME engram_full COMMAND test_engram_add_full LABEL long LOCKS device TIMEOUT 900
               NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)

# engram_lookup_host: hashing against golden engram.hash with ISTA shard 1's tables, row reads and Lookup on the
# loader's synthetic Engram File, the dequantization.
if(UV_EXECUTABLE)
  # alloc_hook.cpp replaces the global operator new to count allocations (HOSTEXP's hook).
  add_executable(test_engram_lookup
          test_lookup_host.cpp
          ${PROJECT_SOURCE_DIR}/test/host/alloc_hook.cpp
  )

  target_link_libraries(test_engram_lookup
      PRIVATE
          ttiom_test_main
          ttiom_dense_testkit
          libttiom
  )

  target_include_directories(test_engram_lookup
      PRIVATE
          ${PROJECT_SOURCE_DIR}/src
  )

  target_compile_definitions(test_engram_lookup
      PRIVATE
          TTIOM_LOADER_FIXTURES="${PROJECT_BINARY_DIR}/test/loader/fixtures"
  )

  ttiom_add_test(NAME engram_lookup_host COMMAND test_engram_lookup LABEL host NEEDS TTIOM_ISTA_DIR TTIOM_DATA_DIR)
  set_tests_properties(engram_lookup_host PROPERTIES FIXTURES_REQUIRED loader_fixtures)
else()
  message(STATUS "uv not found: engram_lookup_host is not registered")
endif()

# engram_model: the whole path on the Model Directory's Engram File (PATH spec § engram_model), one 40-layer stack at
# Config{} with the file-built EngramStage: 367 s (2026-11-07, load 1.1-2.6, io full avg60 0.0-4.4; open 24 s, rows
# 0.6-13 s by the page cache, blocks 1 and 14 49 s, forced s2 and c1 317 s). Writes nothing to disk (reads the Engram
# File through the page cache, and ~570 MB of golden engram.rows).
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^engram_model$'
add_executable(test_engram_model
        test_model.cpp
        ../dense/stack_cases.cpp
        ../dense/stack_cases.hpp
)

# test/dense/blocks first: stack_cases.hpp's fixture.hpp is the blocks fixture, not test/engram's.
target_include_directories(test_engram_model
    PRIVATE
        ${PROJECT_SOURCE_DIR}/test/dense/blocks
        ${PROJECT_SOURCE_DIR}/test/dense
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_engram_model
    PRIVATE
        ttiom_engram_test_support
        ttiom_dense_block_checks
        ttiom_dense_blocks_fixture
)

ttiom_add_test(NAME engram_model COMMAND test_engram_model LABEL model TIMEOUT 1350 LOCKS device ram
               NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)

# engram_bench: Engram lookup latency, warm and after POSIX_FADV_DONTNEED on the Engram File, while a 40-layer stack
# at Config{} runs 8 Prefill chunks and 256 Decode steps (PATH spec § engram_bench); measures only. Run it on a quiet
# machine: 334 s (2026-11-07, load 1.2-2.7, io full avg60 1.0-2.7). Writes nothing to disk (reads the Engram File, cold
# from SSD in its last pass: ~0.53 M distinct rows).
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^engram_bench$' --output-on-failure -V
add_executable(test_engram_bench
        engram_bench.cpp
)

target_link_libraries(test_engram_bench
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME engram_bench COMMAND test_engram_bench LABEL model TIMEOUT 1350 LOCKS device ram
               NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
