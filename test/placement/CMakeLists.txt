# SPDX-License-Identifier: Apache-2.0

# The placement tests (002-ENGINE/POLICY). host_placement needs no generated data.
add_executable(test_placement
        placement_test.hpp
        test_config.cpp
        test_golden.cpp
        test_policy_perf.cpp
        test_strata_policy.cpp
        test_trace.cpp
        test_usage_profile.cpp
)

target_link_libraries(test_placement
    PRIVATE
        ttiom_test_main
        ttiom_placement
)

target_compile_definitions(test_placement
    PRIVATE
        TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch"
        TTIOM_PROJECT_VERSION="${PROJECT_VERSION}"
        TTIOM_PLACEMENT_GOLDEN="${PROJECT_SOURCE_DIR}/test/data/placement"
        TTIOM_PLACEMENT_INPUTS="${CMAKE_CURRENT_BINARY_DIR}/inputs"
        TTIOM_TEST_TIMEOUT_FACTOR=${TTIOM_TEST_TIMEOUT_FACTOR}
)

# xxhash.h for the heat digests; SYSTEM hides its warnings.
target_include_directories(test_placement SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xxhash)

ttiom_add_test(NAME host_placement COMMAND test_placement --test-suite-exclude=golden,perf LABEL host)
# The 50 µs bound is checked only in a release build without sanitizers, with factor 1.
ttiom_add_test(NAME host_placement_perf COMMAND test_placement --test-suite=perf LABEL host)

# strata_oracle.py regenerates test/data/placement/*.json byte for byte, and writes
# each scenario's routing trace, shipped profile and final heat into the build tree:
# the inputs of the golden replay.
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the placement oracle and golden tests are not registered")
  return()
endif()

set(placement_inputs ${CMAKE_CURRENT_BINARY_DIR}/inputs)  # = TTIOM_PLACEMENT_INPUTS
ttiom_add_test(NAME placement_oracle
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/placement/strata_oracle.py
                       --check --inputs ${placement_inputs}
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(placement_oracle PROPERTIES FIXTURES_SETUP placement_inputs)
# The oracle uses no BLAS: numpy's import would start one spinning OpenBLAS thread per core, ~2 s of CPU.
set_property(TEST placement_oracle APPEND PROPERTY ENVIRONMENT_MODIFICATION OPENBLAS_NUM_THREADS=set:1)

ttiom_add_test(NAME host_placement_golden COMMAND test_placement --test-suite=golden LABEL host TIMEOUT 300)
set_tests_properties(host_placement_golden PROPERTIES FIXTURES_REQUIRED placement_inputs)
