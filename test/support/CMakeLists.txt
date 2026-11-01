# SPDX-License-Identifier: Apache-2.0

# doctest's main and ttiom::test::require_path, for every C++ test executable.
add_library(ttiom_test_main STATIC
        main.cpp
        test_paths.cpp
        test_paths.hpp
)

target_include_directories(ttiom_test_main
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ttiom_test_main
    PUBLIC
        doctest::doctest
)
