# SPDX-License-Identifier: Apache-2.0

# The OpenAI-compatible server's library (003-SERVER): host only, outside libttiom, linking ttiom_protocol,
# ttiom_chat, nlohmann json, OpenSSL and zlib and never libttiom or tt-metal. Headers sit next to the sources, included as
# "server/<name>.hpp".
add_library(ttiom_server STATIC
        chat_completions.cpp
        chat_completions.hpp
        cache_api.cpp
        cache_api.hpp
        cache_identity.cpp
        cache_identity.hpp
        cache_log.cpp
        cache_log.hpp
        command_line.cpp
        command_line.hpp
        config.cpp
        config.hpp
        engine_child.cpp
        engine_child.hpp
        generation.cpp
        generation.hpp
        http_error.cpp
        held_response.cpp
        held_response.hpp
        http_error.hpp
        http_parser.cpp
        http_parser.hpp
        http_server.cpp
        http_server.hpp
        http_settings.cpp
        http_settings.hpp
        json_fence.cpp
        json_fence.hpp
        log.cpp
        log.hpp
        models_api.cpp
        models_api.hpp
        request.hpp
        response.cpp
        response.hpp
        responses_api.cpp
        responses_api.hpp
        responses_codec.cpp
        responses_codec.hpp
        responses_compact.cpp
        responses_compact.hpp
        responses_render.cpp
        responses_render.hpp
        responses_request.cpp
        responses_request.hpp
        router.cpp
        router.hpp
        run.cpp
        run.hpp
        scheduler.cpp
        scheduler.hpp
        supervisor.cpp
        supervisor.hpp
        tls.cpp
        tls.hpp
        transport.cpp
        transport.hpp
        wire_json.cpp
        wire_json.hpp
        ${PROJECT_SOURCE_DIR}/src/engine/build_info.hpp
        ${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp
)

target_include_directories(ttiom_server
    PUBLIC
        ${PROJECT_SOURCE_DIR}/src
)

find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)  # reading tag-1 encrypted_content
target_link_libraries(ttiom_server
    PUBLIC
        ttiom_protocol
        ttiom_chat
        Threads::Threads
        nlohmann_json::nlohmann_json
        OpenSSL::SSL
        OpenSSL::Crypto
        ZLIB::ZLIB
)

# The config event's and --version's build info: the engine's script, into this directory (engine/build_info.hpp
# is header only, so libttiom stays unlinked).
add_custom_target(ttiom_server_build_info ALL
    COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR} -DOUT=${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp
            -DVERSION=${PROJECT_VERSION} -P ${PROJECT_SOURCE_DIR}/cmake/TtiomBuildInfo.cmake
    BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/build_info.cpp
    COMMENT "Recording the server's build info"
    VERBATIM
)
add_dependencies(ttiom_server ttiom_server_build_info)
