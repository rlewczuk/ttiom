# SPDX-License-Identifier: Apache-2.0

# ttiom::test::devexp: the host emulation of the Hot Experts' FFN (002-ENGINE/DEVEXP) and the host port of
# act_quant, for DEVEXP's and MOE's tests. Host code only; tt-metal for its BFP packers.
add_library(ttiom_devexp_testkit STATIC
        act_quant.hpp
        act_quant.cpp
        emulation.hpp
        emulation.cpp
)

target_include_directories(ttiom_devexp_testkit
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ttiom_devexp_testkit
    PUBLIC
        libttiom
)

# The emulation's sums and products in a fixed order: no FMA contraction.
target_compile_options(ttiom_devexp_testkit
    PRIVATE
        -ffp-contract=off
)
