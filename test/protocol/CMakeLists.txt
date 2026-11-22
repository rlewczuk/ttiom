# SPDX-License-Identifier: Apache-2.0

# ttiom_protocol's tests (003-SERVER/PROTOCOL-LIB). They read docs/ENGINE-JSONL.md and test/data/protocol/ from the
# source tree and write nothing.
add_executable(test_protocol
        protocol_test.hpp
        test_codes.cpp
        test_doc_lines.cpp
        test_event.cpp
        test_golden.cpp
        test_line_splitter.cpp
        test_never_throws.cpp
        test_request.cpp
        test_stop.cpp
)

target_link_libraries(test_protocol
    PRIVATE
        ttiom_test_main
        ttiom_protocol
)

target_compile_definitions(test_protocol
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

ttiom_add_test(NAME host_protocol COMMAND test_protocol LABEL host)
