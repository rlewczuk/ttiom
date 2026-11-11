# SPDX-License-Identifier: Apache-2.0

# The tests of ttiom's own device ops.

add_executable(test_rounding
        test_rounding.cpp
)

target_link_libraries(test_rounding
    PRIVATE
        ttiom_dense_test_support
)

# rounding_device: generated cases, the golden rounding set and a sample of s2's call records (one per phase,
# site, in-place and tile class); rounding_long: every s2 record; rounding_model: every cs1 record.
ttiom_add_test(NAME rounding_device COMMAND test_rounding --test-case-exclude=*cs1*,*s2?all*
               LABEL device NEEDS TTIOM_DATA_DIR)
# scripts/device-run --device --timeout 1350 -- ctest --test-dir build -R '^rounding_long$'
# TIMEOUT 180 (it takes ~10 s): the long default of 5400 s would let a hang hold the device for 1.5 hours.
ttiom_add_test(NAME rounding_long COMMAND test_rounding --test-case=*s2?all*
               LABEL long TIMEOUT 180 LOCKS device NEEDS TTIOM_DATA_DIR)
# scripts/device-run --device --timeout 1350 -- ctest --test-dir build -R '^rounding_model$'
# TIMEOUT 810 (it takes ~70-125 s): + 30 s kill grace + 300 s reset keeps a hang's device hold under 22.5 min.
ttiom_add_test(NAME rounding_model COMMAND test_rounding --test-case=*cs1*
               LABEL model TIMEOUT 810 LOCKS device NEEDS TTIOM_DATA_DIR)

add_executable(test_ops_row_write
        test_row_write.cpp
)

target_link_libraries(test_ops_row_write
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_row_write_device COMMAND test_ops_row_write LABEL device TIMEOUT 450)

add_executable(test_ops_sinkhorn
        test_sinkhorn.cpp
)

target_include_directories(test_ops_sinkhorn
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_ops_sinkhorn
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_sinkhorn_device COMMAND test_ops_sinkhorn LABEL device TIMEOUT 450 NEEDS TTIOM_DATA_DIR)

add_executable(test_ops_tile_row_write
        test_tile_row_write.cpp
)

target_link_libraries(test_ops_tile_row_write
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_op_tile_row_write_device COMMAND test_ops_tile_row_write LABEL device TIMEOUT 450)
