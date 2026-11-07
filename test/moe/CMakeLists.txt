# SPDX-License-Identifier: Apache-2.0

# MOE's host tests (002-ENGINE/MOE/STEP): MoeStep over fakes of its seams (src/moe/testing.hpp).
add_executable(test_moe_step_host
        fakes.cpp
        fakes.hpp
        test_moe_step_host.cpp
)

# src/moe/testing.hpp and its seams.
target_include_directories(test_moe_step_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_moe_step_host
    PRIVATE
        ttiom_test_main
        libttiom
)

# placement_test.hpp's ProfileFile; its scratch_dir() is not used.
target_compile_definitions(test_moe_step_host PRIVATE TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch")

ttiom_add_test(NAME moe_step_host COMMAND test_moe_step_host LABEL host)
