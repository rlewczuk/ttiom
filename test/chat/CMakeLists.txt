# SPDX-License-Identifier: Apache-2.0

# ttiom_chat's tests (003-SERVER/CHAT-TEMPLATE, OUTPUT-PARSER, CONSTRAINED-DECODING/GRAMMAR-BUILD). They read
# DeepSeek's golden pairs in python/tests/client/encoding/ and test/data/chat/ from the source tree and write nothing.
# ttiom_grammar is linked here only, to compile and match the output grammars.
add_executable(test_chat
        break_event.cpp
        break_event.hpp
        cases.cpp
        cases.hpp
        grammar_check.cpp
        grammar_check.hpp
        parser_stream.cpp
        parser_stream.hpp
        render_check.cpp
        render_check.hpp
        test_cache_cause.cpp
        test_client_json.cpp
        test_golden.cpp
        test_grammar_oracle.cpp
        test_json_schema_grammar.cpp
        test_oracle.cpp
        test_output_grammar.cpp
        test_output_parser.cpp
        test_parser_oracle.cpp
        test_python_json.cpp
        test_render.cpp
        test_render_cause.cpp
        test_render_segments.cpp
)

# The internal headers (src/chat/encode.hpp, python_json.hpp) and ttiom_grammar's test vocabulary
# (test/grammar/vocab.hpp).
target_include_directories(test_chat PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/test)

target_link_libraries(test_chat
    PRIVATE
        ttiom_test_main
        ttiom_chat
        ttiom_grammar
)

target_compile_definitions(test_chat
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

ttiom_add_test(NAME host_chat COMMAND test_chat LABEL host)
set_tests_properties(host_chat PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: wall-clock bounds
