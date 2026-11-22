# SPDX-License-Identifier: Apache-2.0

# MoeStep, DENSE's MoE hook (002-ENGINE/MOE), part of libttiom. It makes the Placement Policy, so libttiom links
# ttiom_placement.
target_sources(libttiom
    PRIVATE
        adapters.cpp
        adapters.hpp
        host_fill.cpp
        host_fill.hpp
        moe_step.cpp
        policy_choice.cpp
        seams.hpp
        skip.cpp
        skip.hpp
        testing.hpp
        waves.cpp
        waves.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/moe/moe_step.hpp
)

target_link_libraries(libttiom PUBLIC ttiom_placement)
