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

# MoeStep's hook phases called directly at dense-fast's layers on golden s2's rows and REF-ISTA's dumps, under the
# forced placements all Hot, mixed and all Cold, and budget 0 against all Cold bit for bit (002-ENGINE/MOE/DIRECT).
# Exits 77 while $TTIOM_MODEL_DIR holds no manifest.json. 5.3 min on a quiet machine (all Hot 4.2 min, of it the
# emulation 3.2 min), peak RSS ~22 GB. Writes nothing but tt-metal's kernel cache; reads the Device Pack's picked
# experts and the ISTA shards through the page cache. Run as its own job:
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^moe_direct$'
add_executable(test_moe_direct
        test_moe_direct.cpp
)

target_link_libraries(test_moe_direct
    PRIVATE
        ttiom_moe_testkit
        ttiom_devexp_testkit
)

ttiom_add_test(NAME moe_direct COMMAND test_moe_direct
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)

# DENSE's PerLayer driver at dense-fast's layers on golden s2's three schedules, with a MoeStep serving the MoE phases
# of the layer under test (LayerForwardHook), under the forced placements all Hot, mixed and all Cold: the picks and
# gate weights at L bitwise the same under all three, every call at L to the MoeStep, and ffn.out against the golden
# one printed (002-ENGINE/MOE/LAYERS). Exits 77 while $TTIOM_MODEL_DIR holds no manifest.json. 4.1 min on a quiet
# machine (27 stacks, each ~3 s open, ≤ 3.5 s initial load, ~5 s of schedules), peak RSS ~19 GB. Writes nothing but tt-metal's kernel cache; reads the Device Pack and the ISTA shards through
# the page cache. Run as its own job:
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^moe_layers$'
add_executable(test_moe_layers
        test_moe_layers.cpp
)

# src/dense/testing.hpp: the stack opened with a RefEngramHook (MoeStack passes Engram null).
target_include_directories(test_moe_layers
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_moe_layers
    PRIVATE
        ttiom_moe_testkit
)

ttiom_add_test(NAME moe_layers COMMAND test_moe_layers
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
