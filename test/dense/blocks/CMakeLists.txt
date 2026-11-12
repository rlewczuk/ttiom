# SPDX-License-Identifier: Apache-2.0

# dense_blocks: the block parts' default device cases on one once-opened LayerStack (fixture.hpp), one case file
# per part; and ttiom_dense_full_test, which builds each part's opt-in dense_<part>_full binary on the same fixture.

add_library(ttiom_dense_blocks_fixture STATIC
        fixture.cpp
        fixture.hpp
)

target_include_directories(ttiom_dense_blocks_fixture
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom_dense_blocks_fixture
    PUBLIC
        ttiom_dense_test_support
)

# What the block parts' checks share (block_checks.hpp): the golden runs' helpers and the trace contract's runs,
# one per binary for every part's named case. Linked by test_dense_blocks and every binary of ttiom_dense_full_test.
add_library(ttiom_dense_block_checks STATIC
        block_checks.cpp
        block_checks.hpp
)

target_include_directories(ttiom_dense_block_checks
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom_dense_block_checks
    PUBLIC
        ttiom_dense_blocks_fixture
)

# A _full binary's default layers (kFullLayers), linked into each binary of ttiom_dense_full_test as an object, so
# its static initializer is kept.
add_library(ttiom_dense_full_default OBJECT
        full_default.cpp
)

target_link_libraries(ttiom_dense_full_default
    PUBLIC
        ttiom_dense_blocks_fixture
)

add_executable(test_dense_blocks
        # BLOCKS-ENTRY's own cases; first in doctest's file order (by __FILE__), which holds while every object has
        # one __FILE__ form: machine.sh's ccache launcher (base_dir) is in the build dir. BLOCKS: open checks it.
        0_blocks.cpp
        hc.cpp
        hc_checks.cpp
        hc_checks.hpp
        attn.cpp
        compress.cpp
        indexer.cpp
        ffn.cpp
        ffn_checks.cpp
        ffn_checks.hpp
        head.cpp
        head_checks.cpp
        head_checks.hpp
)

target_include_directories(test_dense_blocks
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_blocks
    PRIVATE
        ttiom_dense_block_checks
        ttiom_dense_blocks_fixture
)

# Exits 77 before any case while $TTIOM_MODEL_DIR holds no manifest.json. BLOCKS: open is the entry's one open
# (~4.6 s quiet, up to ~9 s while other jobs read nvme1n1; its reason is at the case), shared by every part's cases.
# Recorded exception (docs/TESTING_MANUAL.md § Recorded exceptions): 67.5 s quiet (load 1.3), x 2 = 135 s over the
# Epic's 90 s; INDEXER's four cases (8.8 s) and COMPRESS's each keep one path their Spec requires
# (002-ENGINE/DENSE/INDEXER, 002-ENGINE/DENSE/COMPRESS); the other parts' cases are outside their Scope.
ttiom_add_test(NAME dense_blocks COMMAND test_dense_blocks LABEL device NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)

# ttiom_dense_full_test(<part> [TIMEOUT <s>] <sources>...): a part's opt-in breadth (test/dense/blocks/<part>_full.cpp).
# Adds test_dense_<part>_full from the sources, linked with ttiom_dense_block_checks, and registers dense_<part>_full:
# LABEL long, LOCKS device, TIMEOUT <s> (default 900), NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR. It opens kFullLayers
# (dense-fast's 9 layers) unless its source calls configure_blocks. Each runs as its own device job of <= 7.5 minutes:
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^dense_<part>_full$'
function(ttiom_dense_full_test part)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "TIMEOUT" "")
    if(NOT arg_TIMEOUT)
        set(arg_TIMEOUT 900)
    endif()
    set(target test_dense_${part}_full)
    add_executable(${target} ${arg_UNPARSED_ARGUMENTS})
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(${target} PRIVATE ttiom_dense_block_checks ttiom_dense_blocks_fixture ttiom_dense_full_default)
    ttiom_add_test(NAME dense_${part}_full COMMAND ${target} LABEL long LOCKS device TIMEOUT ${arg_TIMEOUT}
                   NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)
endfunction()

# FFN's breadth: golden s2 and c1 at layers 0, 20 and 39, and the padding rows at layers 14 and 39 too (~1 minute).
ttiom_dense_full_test(ffn ffn_full.cpp ffn_checks.cpp ffn_checks.hpp)

# HC's breadth: the Sinkhorn kernel set, golden s2 and c1 at layers 0, 1, 20 and 39, the lag pairs up to 38→39.
ttiom_dense_full_test(hc hc_full.cpp hc_checks.cpp hc_checks.hpp)

# HEAD's breadth: golden s2 and c1 in every dense-fast schedule, and the seed repeat on c1 (~1 minute).
ttiom_dense_full_test(head head_full.cpp head_checks.cpp head_checks.hpp)

# ATTN's breadth: layers 0, 1, 2 and 20 over every dense_fast() schedule of s2 and c1, and sparse_sdpa on REF's
# kernels/sparse_attn cases; writes nothing to disk.
#   scripts/device-run --device --timeout 900 -- ctest --test-dir build -R '^dense_attn_full$'
ttiom_dense_full_test(attn attn_full.cpp)

# COMPRESS's breadth: the KV sources 2, 14 and 20 and layers 3, 21, 24 and 39 over every dense_fast() schedule of s2
# and c1, with the 32-row prefill steps also run as 31-row steps; writes nothing to disk.
#   scripts/device-run --device --timeout 600 -- ctest --test-dir build -R '^dense_compress_full$'
ttiom_dense_full_test(compress compress_full.cpp)

# INDEXER's breadth at 131,072 positions: the index sources 2, 14, 20 and 24 and layers 3, 21 and 39 over every
# dense_fast() schedule of s2 and c1, chained runs with and without the candidate mask, the synthetic candidate check,
# the scorer against fp64, the valid-length path against the full-capacity one, the allocation check and the time of keeping the key copies current; writes nothing to disk.
#   scripts/device-run --device --timeout 600 -- ctest --test-dir build -R '^dense_indexer_full$'
ttiom_dense_full_test(indexer indexer_full.cpp)
