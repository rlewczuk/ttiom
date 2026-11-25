# SPDX-License-Identifier: Apache-2.0

# The Placement Policy, Usage Profile and routing trace (002-ENGINE/POLICY):
# host only, outside libttiom, linking nothing but nlohmann json.
add_library(ttiom_placement STATIC
        config.cpp
        host_classes.cpp
        usage_profile.cpp
        trace.cpp
        hot_tier.cpp
        hot_tier.hpp
        strata_policy.cpp
        static_policy.cpp
        tiered_policy.cpp
        initial_placement.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/placement/config.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/placement/policy.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/placement/usage_profile.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/placement/trace.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/placement/strata_policy.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/placement/tiered_policy.hpp
)

target_include_directories(ttiom_placement
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(ttiom_placement
    PUBLIC
        nlohmann_json::nlohmann_json
)

# No fused multiply-add: the float32 heat matches the oracle bit for bit.
target_compile_options(ttiom_placement PRIVATE -ffp-contract=off)

# The routing trace header's writer: ttiom <version> placement.policy=<name>.
target_compile_definitions(ttiom_placement PRIVATE TTIOM_PROJECT_VERSION="${PROJECT_VERSION}")
