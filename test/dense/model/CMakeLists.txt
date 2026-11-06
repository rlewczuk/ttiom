# SPDX-License-Identifier: Apache-2.0

# STACK's model tests: one binary, one doctest suite per test, each opening the 40-layer stack at Config{}
# (002-ENGINE/DENSE/STACK spec § Model tests). TIMEOUT 1350 is the 22.5-minute limit; they write nothing to disk.
# dense_full runs as one test per set (plan.md Decision 14). Each runs as its own job, holding the device and ram locks:
#   scripts/device-run --device --ram --timeout 2700 -- ctest --test-dir build -L model -R '^dense_full_c1$'
#   scripts/device-run --device --ram --timeout 2700 -- ctest --test-dir build -L model -R '^dense_full_cs1$'
#   scripts/device-run --device --ram --timeout 2700 -- ctest --test-dir build -L model -R '^dense_long$'
#   scripts/device-run --device --ram --timeout 2700 -- ctest --test-dir build -L model -R '^dense_128k$'
add_executable(test_dense_model
        test_dense_model.cpp
        ../stack_cases.cpp
        ../stack_cases.hpp
        ../support/stack_hooks.hpp
)

target_include_directories(test_dense_model
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/dense
)

target_link_libraries(test_dense_model
    PRIVATE
        ttiom_dense_block_checks
        ttiom_dense_blocks_fixture
)

foreach(suite dense_full_c1 dense_full_cs1 dense_long dense_128k)
  ttiom_add_test(NAME ${suite} COMMAND test_dense_model --test-suite=${suite} LABEL model TIMEOUT 1350
                 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
endforeach()
