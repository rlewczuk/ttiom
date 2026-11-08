# SPDX-License-Identifier: Apache-2.0

# The passkey prompt generator (LONG-CONTEXT), shared by the host case and engine_128k.
add_library(ttiom_engine_passkey STATIC support/passkey.cpp support/passkey.hpp)
target_link_libraries(ttiom_engine_passkey PUBLIC libttiom)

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
        test_passkey.cpp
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
        ttiom_engine_passkey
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
# engine_128k's default check (LONG-CONTEXT): the only case of test_engine that reads $TTIOM_ISTA_DIR.
ttiom_add_test(NAME host_engine_passkey COMMAND test_engine --test-suite=passkey LABEL host NEEDS TTIOM_ISTA_DIR)
# The engine reads only its own model_dir (ENGINE plan decision 4).
ttiom_add_test(NAME host_engine_grep COMMAND sh -c "! grep -rE 'TTIOM_(CHECKPOINT|ISTA)_DIR' app src include"
               WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} LABEL host)

# The model entries (DEVICE): build/ttiom on the real Model Directory, one process at a time. Exits 77 without
# $TTIOM_MODEL_DIR/manifest.json.
add_executable(test_engine_model
        test_engine_model.cpp
        test_engine_128k.cpp
        support/model_run.hpp
        support/subprocess.hpp
)
target_link_libraries(test_engine_model
    PRIVATE
        ttiom_test_main
        libttiom
        ttiom_engine_passkey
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
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 21600 -- ctest --preset model -R '^engine_128k$'
# LONG-CONTEXT: one 130,022-token prefill at context_length 131072: 1718 s of device time (2026-11-08;
# prefill 1673 s, 78 tok/s; decode 2.6 tok/s; load 6.7-10.4, I/O full avg60 0.00-1.73; cold kernel compile
# at the new shapes), 529 MiB written: 0 by the case, 384 MiB of a cold kernel compile's temporaries,
# ~227 MiB of tt-metal's kernel cache, 3.1 MiB of its logs, same accounting. Over the 22.5 min device-job
# rule under its recorded exception (docs/TESTING_MANUAL.md § Recorded exceptions); its default checks are
# host_engine_passkey and host_engine_requests' 131,056-token case.
ttiom_add_test(NAME engine_128k COMMAND test_engine_model --test-case=128k
               LABEL model TIMEOUT 21600 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
