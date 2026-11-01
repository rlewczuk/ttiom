# SPDX-License-Identifier: Apache-2.0

add_executable(ttiom_tests
        test_add.cpp
)

target_link_libraries(ttiom_tests
    PRIVATE
        doctest::doctest
        libttiom
)

add_test(NAME ttiom_tests COMMAND ttiom_tests)

# The device can hang; never let ctest wait forever.
set_tests_properties(ttiom_tests PROPERTIES TIMEOUT 120)
