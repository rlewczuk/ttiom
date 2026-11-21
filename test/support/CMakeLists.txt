# SPDX-License-Identifier: Apache-2.0

# doctest's main with its per-case times (test_times.hpp), ttiom::test::require_path and the header-only REF dump reader
# (ref_dump.hpp, which needs nlohmann json), for every C++ test executable.
find_package(nlohmann_json 3 CONFIG REQUIRED)

add_library(ttiom_test_main STATIC
        main.cpp
        test_paths.cpp
        test_paths.hpp
        test_times.hpp
        ref_dump.hpp
        host_pack_map.hpp
)

target_include_directories(ttiom_test_main
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ttiom_test_main
    PUBLIC
        doctest::doctest
        nlohmann_json::nlohmann_json
)

add_subdirectory(dense)
add_subdirectory(devexp)
