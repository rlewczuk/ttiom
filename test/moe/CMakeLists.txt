# SPDX-License-Identifier: Apache-2.0

add_subdirectory(support)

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

# The device case of MoeStep with real stages at two layers: a forced mixed placement, no allocation inside a step,
# and no buffer in a capture's transients; exits 77 while $TTIOM_MODEL_DIR holds no manifest.json.
add_executable(test_moe_device
        test_moe_device.cpp
)

target_include_directories(test_moe_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_moe_device
    PRIVATE
        ttiom_moe_testkit
)

ttiom_add_test(NAME moe_device COMMAND test_moe_device LABEL device NEEDS TTIOM_MODEL_DIR)
# tt-metal's trace allocation tracker: an offender of the transients check then prints its allocation context.
set_property(TEST moe_device APPEND PROPERTY ENVIRONMENT_MODIFICATION TT_METAL_TRACE_ALLOC_TRACKING=set:1)
