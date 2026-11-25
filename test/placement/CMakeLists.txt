# SPDX-License-Identifier: Apache-2.0

# The Placement sweep's replay (docs/PERF.md § Placement sweep), shared by its test and placement_sweep.
add_library(ttiom_placement_sweep STATIC sweep.cpp sweep.hpp host_emu.cpp host_emu.hpp reader_emu.cpp reader_emu.hpp)
target_include_directories(ttiom_placement_sweep PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ttiom_placement_sweep PUBLIC ttiom_placement)

# placement_sweep: a manual tool (host only, no device), not a test. It alone links libttiom, for the Host Pack's
# record sizes (gguf::Reader); ttiom_placement_sweep and test_placement stay free of it.
add_executable(placement_sweep placement_sweep.cpp)
target_link_libraries(placement_sweep PRIVATE ttiom_placement_sweep libttiom)

# The placement tests (002-ENGINE/POLICY). host_placement needs no generated data.
add_executable(test_placement
        placement_test.hpp
        test_config.cpp
        test_golden.cpp
        test_host_classes.cpp
        test_policy_perf.cpp
        test_strata_policy.cpp
        test_sweep.cpp
        test_three_tier.cpp
        test_tiered_policy.cpp
        test_tiered_properties.cpp
        test_trace.cpp
        test_usage_profile.cpp
)

target_link_libraries(test_placement
    PRIVATE
        ttiom_test_main
        ttiom_placement
        ttiom_placement_sweep
)

target_compile_definitions(test_placement
    PRIVATE
        TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch"
        TTIOM_PROJECT_VERSION="${PROJECT_VERSION}"
        TTIOM_PLACEMENT_GOLDEN="${PROJECT_SOURCE_DIR}/test/data/placement"
        TTIOM_PLACEMENT_INPUTS="${CMAKE_CURRENT_BINARY_DIR}/inputs"
        TTIOM_SHIPPED_PROFILE="${PROJECT_SOURCE_DIR}/data/usage-profile/usage-profile.shipped"
        TTIOM_TEST_TIMEOUT_FACTOR=${TTIOM_TEST_TIMEOUT_FACTOR}
)

# xxhash.h for the heat digests; SYSTEM hides its warnings.
target_include_directories(test_placement SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xxhash)

# The property checks compare heats as tiered does: float, no fused multiply-add.
set_source_files_properties(test_tiered_properties.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)

ttiom_add_test(NAME host_placement COMMAND test_placement --test-suite-exclude=golden,perf,sweep,properties LABEL host)
# tiered's four properties on synthetic traces (POLICY-TIERED/PROPERTIES), traces and profiles in memfd files: 1.72 s
# and 0 B written per case, 4 KiB for the entry (2026-11-25, load 17.0, I/O full avg60 0.0, not quiet).
ttiom_add_test(NAME host_placement_properties COMMAND test_placement --test-suite=properties LABEL host)
# The 50 µs bound is checked only in a release build without sanitizers, with factor 1.
ttiom_add_test(NAME host_placement_perf COMMAND test_placement --test-suite=perf LABEL host)
set_tests_properties(host_placement_perf PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: its bound

# strata_oracle.py regenerates test/data/placement/*.json byte for byte, and writes
# each scenario's routing trace, shipped profile and final heat into the build tree:
# the inputs of the golden replay.
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the placement oracle and golden tests are not registered")
  return()
endif()

set(placement_inputs ${CMAKE_CURRENT_BINARY_DIR}/inputs)  # = TTIOM_PLACEMENT_INPUTS
# OUTPUT: ~270 MiB (the 23 capped 2.1 scenarios ~70 of them), a generated input in the machine-wide cache, written
# again only when the oracle, its data or its locked dependencies change (it imports numpy and xxhash, not ttiom). That
# large because the golden replay needs every scenario's full routing trace (40 layers x 384 experts), as the engine's
# TraceRecorder writes it.
ttiom_add_test(NAME placement_oracle
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/placement/strata_oracle.py
                       --check --inputs ${placement_inputs}
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${placement_inputs}
               INPUTS ${CMAKE_CURRENT_SOURCE_DIR}/strata_oracle.py ${PROJECT_SOURCE_DIR}/test/data/placement
                      ${PROJECT_SOURCE_DIR}/python/pyproject.toml ${PROJECT_SOURCE_DIR}/python/uv.lock)
set_tests_properties(placement_oracle PROPERTIES FIXTURES_SETUP placement_inputs)
# The oracle uses no BLAS: numpy's import would start one spinning OpenBLAS thread per core, ~2 s of CPU.
set_property(TEST placement_oracle APPEND PROPERTY ENVIRONMENT_MODIFICATION OPENBLAS_NUM_THREADS=set:1)
# It runs its scenarios in up to 8 processes (strata_oracle.py main), which ctest counts here.
set_tests_properties(placement_oracle PROPERTIES PROCESSORS 8)

ttiom_add_test(NAME host_placement_golden COMMAND test_placement --test-suite=golden LABEL host TIMEOUT 450)
set_tests_properties(host_placement_golden PROPERTIES FIXTURES_REQUIRED placement_inputs)

# The sweep's replay on the prompt-decode scenario's trace, and on hand-timed traces.
ttiom_add_test(NAME host_placement_sweep COMMAND test_placement --test-suite=sweep LABEL host)
set_tests_properties(host_placement_sweep PROPERTIES FIXTURES_REQUIRED placement_inputs)
