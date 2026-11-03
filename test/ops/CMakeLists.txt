# SPDX-License-Identifier: Apache-2.0

# The tests of ttiom's own device ops.

add_executable(test_rounding
        test_rounding.cpp
)

target_link_libraries(test_rounding
    PRIVATE
        ttiom_dense_test_support
)

# rounding_device: generated cases, the golden rounding set and s2's call records; rounding_model: cs1's.
ttiom_add_test(NAME rounding_device COMMAND test_rounding --test-case-exclude=*cs1*
               LABEL device TIMEOUT 600 NEEDS TTIOM_DATA_DIR)
ttiom_add_test(NAME rounding_model COMMAND test_rounding --test-case=*cs1*
               LABEL model LOCKS device NEEDS TTIOM_DATA_DIR)
