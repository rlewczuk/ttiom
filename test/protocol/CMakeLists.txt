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

# 003-SERVER/CONFORMANCE: the protocol scenarios against build/ttiom --fake-backend and the fake engine, one suite each;
# each suite's scenarios run concurrently (an entry lasts about its longest, ~7 s). Writes nothing.
add_executable(test_conformance
        conformance/driver.cpp
        conformance/driver.hpp
        conformance/test_conformance.cpp
)
target_link_libraries(test_conformance
    PRIVATE
        ttiom_test_main
        ttiom_protocol
)
add_dependencies(test_conformance ttiom ttiom_fake_engine)
target_compile_definitions(test_conformance
    PRIVATE
        TTIOM_BIN="$<TARGET_FILE:ttiom>"
        TTIOM_FAKE_ENGINE_BIN="$<TARGET_FILE:ttiom_fake_engine>"
)
ttiom_add_test(NAME host_conformance_ttiom COMMAND test_conformance --test-suite=conformance_ttiom LABEL host)
ttiom_add_test(NAME host_conformance_fake COMMAND test_conformance --test-suite=conformance_fake LABEL host)
# The driver's timing bounds are multiplied by this factor (spec § Driver), which sanitizer builds raise.
set_property(TEST host_conformance_ttiom host_conformance_fake APPEND PROPERTY ENVIRONMENT
        "TTIOM_TEST_TIMEOUT_FACTOR=${TTIOM_TEST_TIMEOUT_FACTOR}")
