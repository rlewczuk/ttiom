# SPDX-License-Identifier: Apache-2.0

# The engine's tests (002-ENGINE/ENGINE): one executable, one ctest entry host_engine_<part> per part's suite.
add_executable(test_engine
        test_codec.cpp
        test_config.cpp
        test_engine_requests.cpp
        test_engine_score.cpp
        test_fake_backend.cpp
        support/engine_harness.hpp
)

# The codec tests use TOKENIZER's tiny vocabulary (test/tokenizer/tiny_gguf.hpp includes tokenizer/unicode.h).
target_include_directories(test_engine
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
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
ttiom_add_test(NAME host_engine_seam COMMAND test_engine --test-suite=seam LABEL host)
ttiom_add_test(NAME host_engine_requests COMMAND test_engine --test-suite=requests LABEL host)
ttiom_add_test(NAME host_engine_score COMMAND test_engine --test-suite=score LABEL host)
