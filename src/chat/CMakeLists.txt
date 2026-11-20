# SPDX-License-Identifier: Apache-2.0

# The chat side of the OpenAI-compatible server (003-SERVER): DeepSeek's chat template rendering `parts` prompts
# (and the output parser). Host only, linking nothing but ttiom_protocol and nlohmann json.
add_library(ttiom_chat STATIC
        encode.hpp
        python_json.cpp
        python_json.hpp
        template.cpp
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
