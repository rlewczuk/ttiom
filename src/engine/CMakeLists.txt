# SPDX-License-Identifier: Apache-2.0

# The engine library (002-ENGINE/ENGINE), part of libttiom: the config key registry, the Backend seam,
# the codecs, FakeBackend, the request loop (Engine) and its score requests.
target_sources(libttiom
    PRIVATE
        codec.cpp
        config.cpp
        device_backend.cpp
        engine.cpp
        fake_backend.cpp
        generate.cpp
        protocol.cpp
        protocol.hpp
        request.hpp
        score.cpp
        score.hpp
        build_info.hpp
        ${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/backend.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/codec.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/config.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/engine.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/fake_backend.hpp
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
