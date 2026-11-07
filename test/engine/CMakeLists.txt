# SPDX-License-Identifier: Apache-2.0

# The engine's tests (002-ENGINE/ENGINE): one executable, one ctest entry host_engine_<part> per part's suite.
add_executable(test_engine
        test_codec.cpp
        test_config.cpp
        test_device_backend.cpp
        test_engine_process.cpp
        test_engine_requests.cpp
        test_engine_score.cpp
        test_fake_backend.cpp
        test_foreign_output.cpp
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
ttiom_add_test(NAME host_engine_device COMMAND test_engine --test-suite=device LABEL host)
ttiom_add_test(NAME host_engine_process COMMAND test_engine --test-suite=process LABEL host)
# The engine reads only its own model_dir (ENGINE plan decision 4).
ttiom_add_test(NAME host_engine_grep COMMAND sh -c "! grep -rE 'TTIOM_(CHECKPOINT|ISTA)_DIR' app src include"
               WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} LABEL host)

# The model entries (DEVICE): build/ttiom on the real Model Directory, one process at a time. Exits 77 without
# $TTIOM_MODEL_DIR/manifest.json.
add_executable(test_engine_model
        test_engine_model.cpp
        support/model_run.hpp
        support/subprocess.hpp
)
target_link_libraries(test_engine_model
    PRIVATE
        ttiom_test_main
        libttiom
)
target_compile_definitions(test_engine_model
    PRIVATE
        TTIOM_BIN="$<TARGET_FILE:ttiom>"
)
add_dependencies(test_engine_model ttiom)

# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_startup$'
# 28.8 s of device time (load 0.4, I/O full avg60 1.4; warm kernel cache), 2.6 MiB written (2.3 MiB of it
# tt-metal's logs), by the accounting of 002-ENGINE/TEST-WRITES-TTMETAL-LOGS.
ttiom_add_test(NAME engine_startup COMMAND test_engine_model --test-case=startup
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_smoke$'
# Two build/ttiom runs: 55.8 s of device time (load 0.7, I/O full avg60 6.4, just over quiet; warm
# kernel cache), 5.1 MiB written (2.1 MiB of it tt-metal's logs), same accounting.
ttiom_add_test(NAME engine_smoke COMMAND test_engine_model --test-case=smoke
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
