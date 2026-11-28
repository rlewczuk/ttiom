# SPDX-License-Identifier: Apache-2.0

# The chat side of the OpenAI-compatible server (003-SERVER): DeepSeek's chat template rendering `parts` prompts
# and the output parser reading its output. Host only, linking nothing but ttiom_protocol and nlohmann json.
add_library(ttiom_chat STATIC
        cache_cause.cpp
        client_json.cpp
        encode.hpp
        grammar_writer.cpp
        grammar_writer.hpp
        json_schema_grammar.cpp
        json_schema_grammar.hpp
        output_constraint.cpp
        output_parser.cpp
        python_json.cpp
        python_json.hpp
        template.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/cache_cause.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/client_json.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/output_constraint.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/output_parser.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/start.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/chat/template.hpp
)

target_include_directories(ttiom_chat
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom_chat
    PUBLIC
        ttiom_protocol
        nlohmann_json::nlohmann_json
)
