# SPDX-License-Identifier: Apache-2.0

# ttiom::test::dense: host-only support for the dense path's tests (metrics and
# REF's tie rule, golden readers, selections, REF's numbers). No device, no libttiom.
add_library(ttiom_dense_testkit STATIC
        host_tensor.hpp
        metrics.hpp
        metrics.cpp
        golden.hpp
        golden.cpp
        selection.hpp
        selection.cpp
        ref_report.hpp
        ref_report.cpp
)

target_include_directories(ttiom_dense_testkit
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ttiom_dense_testkit
    PUBLIC
        ttiom_test_main
)

# An FMA changes the bits of hc_post and the sums the tests compare bitwise.
target_compile_options(ttiom_dense_testkit
    PRIVATE
        -ffp-contract=off
)
