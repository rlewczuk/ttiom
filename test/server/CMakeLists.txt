# SPDX-License-Identifier: Apache-2.0

# The server's tests (003-SERVER), one executable shared by every server Sub-issue.
add_executable(test_server
        spec_keys.hpp
        test_command_line.cpp
        test_config.cpp
        test_log.cpp
)

# The process cases run build/ttiom-server through the engine tests' Subprocess (header only).
target_include_directories(test_server PRIVATE ${PROJECT_SOURCE_DIR}/test/engine/support)
add_dependencies(test_server ttiom-server)
target_compile_definitions(test_server
    PRIVATE
        TTIOM_SERVER_BIN="$<TARGET_FILE:ttiom-server>"
        TTIOM_PROJECT_VERSION="${PROJECT_VERSION}"
)

target_link_libraries(test_server
    PRIVATE
        ttiom_test_main
        ttiom_server
)

ttiom_add_test(NAME host_server_config COMMAND test_server --test-suite=config LABEL host)
