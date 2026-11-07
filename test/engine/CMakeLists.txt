# SPDX-License-Identifier: Apache-2.0

# The engine's tests (002-ENGINE/ENGINE): one executable, one ctest entry host_engine_<part> per part's suite.
add_executable(test_engine
        test_config.cpp
)

target_link_libraries(test_engine
    PRIVATE
        ttiom_test_main
        libttiom
)

# The build-info case runs git in the source tree and checks the version against the project's.
target_compile_definitions(test_engine
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        TTIOM_VERSION="${PROJECT_VERSION}"
)

ttiom_add_test(NAME host_engine_config COMMAND test_engine --test-suite=config LABEL host)
