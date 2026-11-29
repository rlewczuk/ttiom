# SPDX-License-Identifier: Apache-2.0

# The engine library (002-ENGINE/ENGINE), part of libttiom: the config key registry, the Backend seam,
# the codecs, FakeBackend, the host memory ledger, the request loop (Engine), its score requests and the step watchdog
# (Watchdog, TimedBackend), the device backend and the foreign output redirection.
target_sources(libttiom
    PRIVATE
        backend.cpp
        cache_break.cpp
        cache_break.hpp
        cache_dump.cpp
        cache_dump.hpp
        cache_commands.cpp
        cache_commands.hpp
        cache_lookup.cpp
        cache_lookup.hpp
        cache_reads.cpp
        cache_reads.hpp
        codec.cpp
        config.cpp
        device_backend.cpp
        engine.cpp
        fake_backend.cpp
        hardware_defaults.cpp
        hardware_defaults.hpp
        kv_reach.cpp
        kv_reach.hpp
        foreign_output.cpp
        foreign_output.hpp
        generate.cpp
        memory_ledger.cpp
        memory_ledger.hpp
        prompt_cache.cpp
        prompt_cache.hpp
        prompt_check.cpp
        prompt_check.hpp
        render_check.cpp
        render_check.hpp
        events.cpp
        events.hpp
        request.hpp
        scheduler.cpp
        scheduler.hpp
        score.cpp
        score.hpp
        watchdog.cpp
        build_info.hpp
        ${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/backend.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/codec.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/config.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/device_backend.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/engine.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/fake_backend.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/engine/watchdog.hpp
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

# The Prompt Cache's store (prompt_cache.cpp); Engine::prompt_cache() hands tests a forward-declared view of it.
target_link_libraries(libttiom PRIVATE ttiom_prompt_cache)
