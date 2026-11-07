# SPDX-License-Identifier: Apache-2.0

# The engine's tests (002-ENGINE/ENGINE): one executable, one ctest entry host_engine_<part> per part's suite.
add_executable(test_engine
        test_codec.cpp
        test_config.cpp
        test_engine_process.cpp
        test_engine_requests.cpp
        test_engine_score.cpp
        test_fake_backend.cpp
        support/engine_harness.hpp
        support/subprocess.hpp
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

# The build-info case runs git in the source tree and checks the version against the project's; the process cases
# run build/ttiom and read docs/engine.md.
target_compile_definitions(test_engine
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        TTIOM_VERSION="${PROJECT_VERSION}"
        TTIOM_BIN="$<TARGET_FILE:ttiom>"
)
add_dependencies(test_engine ttiom)

ttiom_add_test(NAME host_engine_config COMMAND test_engine --test-suite=config LABEL host)
ttiom_add_test(NAME host_engine_seam COMMAND test_engine --test-suite=seam LABEL host)
ttiom_add_test(NAME host_engine_requests COMMAND test_engine --test-suite=requests LABEL host)
ttiom_add_test(NAME host_engine_score COMMAND test_engine --test-suite=score LABEL host)
ttiom_add_test(NAME host_engine_process COMMAND test_engine --test-suite=process LABEL host)
# The engine reads only its own model_dir (ENGINE plan decision 4).
ttiom_add_test(NAME host_engine_grep COMMAND sh -c "! grep -rE 'TTIOM_(CHECKPOINT|ISTA)_DIR' app src include"
               WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} LABEL host)
