# SPDX-License-Identifier: Apache-2.0

# The engine library (002-ENGINE/ENGINE), part of libttiom: the config key registry so far.
target_sources(libttiom
    PRIVATE
        config.cpp
        build_info.hpp
        ${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/config.hpp
)

# The config event's build info, regenerated at every build without a reconfigure: the script rewrites
# build_info.cpp only when the commit, the dirty flag, tt-metal's package version or the version change.
add_custom_target(ttiom_build_info ALL
    COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR} -DOUT=${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp
            -DVERSION=${PROJECT_VERSION} -P ${PROJECT_SOURCE_DIR}/cmake/TtiomBuildInfo.cmake
    BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp
    COMMENT "Recording the build info"
    VERBATIM
)
add_dependencies(libttiom ttiom_build_info)
