# SPDX-License-Identifier: Apache-2.0

# Engine JSONL protocol 4 (docs/ENGINE-JSONL.md) as C++ types, parsing and serialization (003-SERVER/PROTOCOL-LIB):
# host only, shared by the engine and build/ttiom-server, linking nothing but nlohmann json.
add_library(ttiom_protocol STATIC
        codes.cpp
        event.cpp
        line_splitter.cpp
        request.cpp
        stop.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/protocol/event.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/protocol/line_splitter.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/protocol/request.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/protocol/version.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/protocol/stop.hpp
)

target_include_directories(ttiom_protocol
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(ttiom_protocol
    PUBLIC
        nlohmann_json::nlohmann_json
)
