# SPDX-License-Identifier: Apache-2.0

# ttiom_chat's tests (003-SERVER/CHAT-TEMPLATE, OUTPUT-PARSER). They read DeepSeek's golden pairs in
# python/tests/client/encoding/ and test/data/chat/ from the source tree and write nothing.
add_executable(test_chat
        cases.cpp
        cases.hpp
        parser_stream.cpp
        parser_stream.hpp
        test_golden.cpp
        test_oracle.cpp
        test_output_parser.cpp
        test_parser_oracle.cpp
        test_python_json.cpp
        test_render.cpp
)

# The internal headers (src/chat/encode.hpp, python_json.hpp).
target_include_directories(test_chat PRIVATE ${PROJECT_SOURCE_DIR}/src)

target_link_libraries(test_chat
    PRIVATE
        ttiom_test_main
        ttiom_chat
)

target_compile_definitions(test_chat
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

ttiom_add_test(NAME host_chat COMMAND test_chat LABEL host)
