# SPDX-License-Identifier: Apache-2.0

# engram_device: EngramStage's default device cases on one once-opened LayerStack of layers {1, 14} (fixture.hpp);
# engram_full: the Device add checks over the rest of dense-fast, opt-in.

add_library(ttiom_engram_test_support STATIC
        add_checks.cpp
        add_checks.hpp
        fixture.cpp
        fixture.hpp
        golden_source.cpp
        golden_source.hpp
        stamp_moe_hook.hpp
        switch_source.hpp
)

target_include_directories(ttiom_engram_test_support
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom_engram_test_support
    PUBLIC
        ttiom_dense_test_support
)

add_executable(test_engram_add
        test_add.cpp
)

target_link_libraries(test_engram_add
    PRIVATE
        ttiom_engram_test_support
)

# Exits 77 before any case while $TTIOM_MODEL_DIR holds no manifest.json. One LayerStack::open of layers {1, 14},
# shared by every case: 14.1 s quiet (open 4.8 s, every case <= 2.4 s), counted in the device label's recorded
# exception (docs/TESTING_MANUAL.md § Recorded exceptions).
ttiom_add_test(NAME engram_device COMMAND test_engram_add LABEL device NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)

add_executable(test_engram_add_full
        test_add_full.cpp
)

target_link_libraries(test_engram_add_full
    PRIVATE
        ttiom_engram_test_support
)

# The Device add checks over every dense_fast() schedule of s2 and c1, layers 1 and 14 (31.4 s quiet, load 3.3); writes nothing
# to disk.
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^engram_full$'
ttiom_add_test(NAME engram_full COMMAND test_engram_add_full LABEL long LOCKS device TIMEOUT 900
               NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)
