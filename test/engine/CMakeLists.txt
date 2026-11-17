# SPDX-License-Identifier: Apache-2.0

# The passkey prompt generator (LONG-CONTEXT), shared by the host case and engine_128k.
add_library(ttiom_engine_passkey STATIC support/passkey.cpp support/passkey.hpp)
target_link_libraries(ttiom_engine_passkey PUBLIC libttiom)

# The engine's tests (002-ENGINE/ENGINE): one executable, one ctest entry host_engine_<part> per part's suite.
add_executable(test_engine
        test_breakdown.cpp
        test_codec.cpp
        test_coded_mode.cpp
        test_config.cpp
        test_device_backend.cpp
        test_engine_process.cpp
        test_engine_requests.cpp
        test_engine_score.cpp
        test_engine_sessions.cpp
        test_scheduler.cpp
        test_fake_backend.cpp
        test_foreign_output.cpp
        test_passkey.cpp
        test_engine_passage.cpp
        test_engine_batch_host.cpp
        support/batch_run.hpp
        support/engine_harness.hpp
        support/passage.hpp
        support/subprocess.hpp
)

# The codec tests use TOKENIZER's tiny vocabulary (test/tokenizer/tiny_gguf.hpp includes tokenizer/unicode.h); the
# coded_mode cases moe/adapters.hpp and the loader fixtures (loader_test.hpp).
target_include_directories(test_engine
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/loader
)

target_link_libraries(test_engine
    PRIVATE
        ttiom_test_main
        libttiom
        ttiom_engine_passkey
)

# The build-info case runs git in the source tree and checks the version against the project's; the process cases
# run build/ttiom and read docs/engine.md; the timeout factor scales requests' cancel-latency bound.
target_compile_definitions(test_engine
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
        TTIOM_VERSION="${PROJECT_VERSION}"
        TTIOM_BIN="$<TARGET_FILE:ttiom>"
        TTIOM_TEST_TIMEOUT_FACTOR=${TTIOM_TEST_TIMEOUT_FACTOR}
        TTIOM_LOADER_FIXTURES="${PROJECT_BINARY_DIR}/test/loader/fixtures"
)
add_dependencies(test_engine ttiom)

ttiom_add_test(NAME host_engine_breakdown COMMAND test_engine --test-suite=breakdown LABEL host)
ttiom_add_test(NAME host_engine_config COMMAND test_engine --test-suite=config LABEL host)
ttiom_add_test(NAME host_engine_seam COMMAND test_engine --test-suite=seam LABEL host)
ttiom_add_test(NAME host_engine_requests COMMAND test_engine --test-suite=requests LABEL host)
ttiom_add_test(NAME host_engine_score COMMAND test_engine --test-suite=score LABEL host)
ttiom_add_test(NAME host_engine_device COMMAND test_engine --test-suite=device LABEL host)
ttiom_add_test(NAME host_engine_process COMMAND test_engine --test-suite=process LABEL host)
# CODED-MODE: make_backend on the loader fixtures; its own entry, so that the others need no loader_fixtures.
ttiom_add_test(NAME host_engine_coded_mode COMMAND test_engine --test-suite=coded_mode LABEL host)
set_tests_properties(host_engine_coded_mode PROPERTIES FIXTURES_REQUIRED loader_fixtures)
# CODED-MODE: build/ttiom under cache.expert_form=coded on symlinks to $TTIOM_MODEL_DIR's files without the Coded Pack.
# It reads only the real model's headers and opens no device (it fails at step moe); host like host_engine_passkey.
ttiom_add_test(NAME host_engine_coded_startup COMMAND test_engine --test-suite=coded_startup LABEL host
               NEEDS TTIOM_MODEL_DIR)
ttiom_add_test(NAME host_engine_sessions COMMAND test_engine --test-suite=sessions LABEL host)
# The batch_* model entries' default check (BATCH/TESTS): their four bodies on --fake-backend at sessions=8.
ttiom_add_test(NAME host_engine_batch COMMAND test_engine --test-suite=batch LABEL host)
# engine_128k's default check (LONG-CONTEXT): the only case of test_engine that reads $TTIOM_ISTA_DIR.
ttiom_add_test(NAME host_engine_passkey COMMAND test_engine --test-suite=passkey LABEL host NEEDS TTIOM_ISTA_DIR)
# engine_score's and engine_cancel's default check (MODEL): test/data/engine/passage.txt's token count.
ttiom_add_test(NAME host_engine_passage COMMAND test_engine --test-suite=passage LABEL host NEEDS TTIOM_ISTA_DIR)
# The engine reads only its own model_dir (ENGINE plan decision 4).
ttiom_add_test(NAME host_engine_grep COMMAND sh -c "! grep -rE 'TTIOM_(CHECKPOINT|ISTA)_DIR' app src include"
               WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} LABEL host)

# The model entries (DEVICE): build/ttiom on the real Model Directory, one process at a time. Exits 77 without
# $TTIOM_MODEL_DIR/manifest.json.
add_executable(test_engine_model
        test_engine_model.cpp
        test_engine_128k.cpp
        test_engine_batch.cpp
        support/batch_run.hpp
        support/model_run.hpp
        support/passage.hpp
        support/subprocess.hpp
)
target_link_libraries(test_engine_model
    PRIVATE
        ttiom_test_main
        libttiom
        ttiom_engine_passkey
)
# MODEL's cases read test/data/engine/passage.txt.
target_compile_definitions(test_engine_model
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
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
# MODEL: one score request of the passage's 1,064 tokens.
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_score$'
# 105.8 s of device time (2026-11-08; startup and cache_loaded, then 67 s of score windows; ppl 1.08, the
# chapter is memorised; load 2.5-6.8, I/O full avg60 0.05 at start, up to 23 from the run's own model reads),
# 6.4 MiB written: 1.5 MiB by the case (its stdout lines), 2.6 MiB of kernel-compile temporaries, 2.3 MiB of
# tt-metal's logs, by the accounting before 002-ENGINE/ENGINE/TEST-WRITES-NEGATIVE-ENTRY, whose kernel-compile
# line also held build/ttiom's logs: these figures count the logs twice.
ttiom_add_test(NAME engine_score COMMAND test_engine_model --test-case=score
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# MODEL: one 16-token greedy request, then the learned profile read back.
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_learned$'
# 38.6 s of device time (2026-11-08, run right after engine_startup; load 6.2 at start, 2.8 at end, I/O full
# avg60 0.00 at start, 23 at end from the run's own model reads; warm kernel cache), 2.7 MiB written: 0.4 MiB
# by the case (build/ttiom's writes besides its logs), 2.3 MiB of tt-metal's logs, by the accounting of
# 002-ENGINE/ENGINE/TEST-WRITES-NEGATIVE-ENTRY.
ttiom_add_test(NAME engine_learned COMMAND test_engine_model --test-case=learned
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# MODEL: A, B cancelled at P/2 of its 8,192-token prefill, then C.
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_cancel$'
# 250.9 s of device time (2026-11-08; A's prefill 121 s with cold kernel compiles, C 30.4 s, B's final 27.8 s
# after the cancel; load 0.5-11.1, I/O full avg60 3.9 at start, up to 19 from the run's own model reads), 76 MiB
# written: 0 by the case, 56 MiB of a cold kernel compile's temporaries, 31 MiB of tt-metal's kernel cache,
# 3.0 MiB of its logs, by the accounting before 002-ENGINE/ENGINE/TEST-WRITES-NEGATIVE-ENTRY, whose
# kernel-compile line also held build/ttiom's logs: these figures count the logs twice.
ttiom_add_test(NAME engine_cancel COMMAND test_engine_model --test-case=cancel
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# DEVICE-BACKEND: four staggered requests at sessions=4 × 16K, the 1,000-token one alone, then 32 × 128K under
# the slot floor (startup_failed).
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_sessions4$'
# 203.8 s of device time (2026-11-15; three startups of 35-42 s, cold kernel compiles at the new shapes; ready
# kv_mib 331.74, cache_slots 608; run 3: 45 slots, 0 in layer 1; load 2.6 at start, 4.6 at end, I/O full avg60
# 0.09 at start, 19 at end from the run's own model reads), 2.2 MiB written: 0 by the case, 2.2 MiB of tt-metal's
# logs, besides a cold compile's 142.7 MiB of temporaries and 102.6 MiB of tt-metal's kernel cache.
ttiom_add_test(NAME engine_sessions4 COMMAND test_engine_model --test-case=sessions4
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

# BATCH/TESTS: the 32 committed prompts at sessions=32 × context_length 4096 (support/batch_run.hpp; default check
# host_engine_batch).
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram -- ctest --preset model -R '^batch_concurrent$'
# 578.5 s of device time (2026-11-15; startup 16 s, ready kv_mib 728.65, cache_slots 589; cold kernel compiles at the
# new shapes; load 3.1 at start, 14.5 at end, I/O full avg60 0.12 at start, 0.00 at end), 0 MiB written by the case,
# 3.5 MiB of tt-metal's logs, besides a cold compile's 87.3 MiB of temporaries and 62.7 MiB of its kernel cache.
ttiom_add_test(NAME batch_concurrent COMMAND test_engine_model --test-case=batch_concurrent
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram -- ctest --preset model -R '^batch_queue$'
# 378.7 s of device time (2026-11-15; the 33rd request queued 29.6 s; load 14.5 at start, 12.5 at end, I/O full
# avg60 0.04-0.06), 0 MiB written by the case, 3.5 MiB of tt-metal's logs, besides 30.4 MiB of kernel-compile
# temporaries and 19.3 MiB of its kernel cache.
ttiom_add_test(NAME batch_queue COMMAND test_engine_model --test-case=batch_queue
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram -- ctest --preset model -R '^batch_cancel$'
# 370.1 s of device time (2026-11-15; r7 ended cancel after 16 tokens; load 14.5 at start and end, I/O full avg60
# 0.00-0.04), 4.6 MiB written by the case (the kept stdout and stderr lines), 3.5 MiB of tt-metal's logs.
ttiom_add_test(NAME batch_cancel COMMAND test_engine_model --test-case=batch_cancel
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 21600 -- ctest --preset model -R '^batch_repro$'
# 1846 s of device time (2026-11-15; engines A 601 s, B0 610 s, B1 635 s, each under 22.5 min; load 0.8 at start,
# 14.1 at end, I/O full avg60 3.5 at start, 0.0 at end), 10.3 MiB written by the case (the kept lines), 3.5 MiB of
# tt-metal's logs, 0 MiB of its kernel cache (warm; a cold run wrote 10.3 MiB to it and 23.6 MiB of kernel-compile
# temporaries). Over 22.5 min as a whole (docs/TESTING_MANUAL.md § Recorded exceptions).
ttiom_add_test(NAME batch_repro COMMAND test_engine_model --test-case=batch_repro
               LABEL model TIMEOUT 5400 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# CODED-BATCH: batch_concurrent's and batch_repro's bodies in the Coded Form mode (cache.expert_form=coded; exit 77
# without the model's coded-pack.gguf).
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram -- ctest --preset model -R '^batch_concurrent_coded$'
# 553.9 s of device time (2026-11-17; load 2.2 at start, 14.8 at end, I/O full avg60 0.36 at start, 0.00 at end),
# 0 MiB written by the case (0.6 MiB of kept lines), 5.9 MiB of tt-metal's logs, besides a cold compile's 81.2 MiB of
# temporaries and 56.4 MiB of its kernel cache.
ttiom_add_test(NAME batch_concurrent_coded COMMAND test_engine_model --test-case=batch_concurrent_coded
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 21600 -- ctest --preset model -R '^batch_repro_coded$'
# 1822 s of device time (2026-11-17; engines A 587 s, B0 605 s, B1 630 s, each under 22.5 min; cache_slots 817; load
# 6.3 at start, 14.7 at end, I/O full avg60 8.6 at start, 0.0 at end), 0 MiB written by the case (1.3 MiB of kept
# lines), 5.8 MiB of tt-metal's logs, besides 40.6 MiB of kernel-compile temporaries and 19.1 MiB of its kernel
# cache. Over 22.5 min as a whole (docs/TESTING_MANUAL.md § Recorded exceptions).
ttiom_add_test(NAME batch_repro_coded COMMAND test_engine_model --test-case=batch_repro_coded
               LABEL model TIMEOUT 5400 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# BATCH/TESTS' reports (ttiom-eval batch-speed and batch-quality, python/src/ttiom/eval/batch.py; default check
# python/tests/eval/test_batch.py): each engine a nested scripts/device-run job, which inherits TTIOM_LOCKS_HELD.
# Exit 0 means the report was written under $TTIOM_DATA_DIR/eval; there is no threshold.
if(UV_EXECUTABLE)
  # Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
  #   scripts/device-run --device --ram -- ctest --preset model -R '^batch_bench$'
  # 1768 s of device time (2026-11-15, report 20261115-025624-batch-speed; three engines, N = 32 the longest; load
  # 7.9 at start, 15.8 at end, I/O full avg60 0.00), 47.2 MiB written by the case (the report and the engines'
  # stderr logs under $TTIOM_DATA_DIR/eval), 3.5 MiB of tt-metal's logs, 31.2 MiB of its kernel cache. Over 22.5 min
  # as a whole (docs/TESTING_MANUAL.md § Recorded exceptions).
  ttiom_add_test(NAME batch_bench
                 COMMAND ${UV_EXECUTABLE} run --project python --frozen ttiom-eval batch-speed
                         --engine $<TARGET_FILE:ttiom> --timeout 3600
                 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                 LABEL model TIMEOUT 3600 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
  # Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
  #   scripts/device-run --device --ram -- ctest --preset model -R '^batch_quality$'
  # 1387 s of device time (2026-11-15, report 20261115-032552-batch-quality; three engines, loaded the longest; load
  # 15.8 at start, 12.8 at end, I/O full avg60 0.00), 20.0 MiB written by the case (the report, run.tsv files and
  # stderr logs under $TTIOM_DATA_DIR/eval), 3.6 MiB of tt-metal's logs. Over 22.5 min as a whole (Recorded
  # exceptions).
  ttiom_add_test(NAME batch_quality
                 COMMAND ${UV_EXECUTABLE} run --project python --frozen ttiom-eval batch-quality
                         --engine $<TARGET_FILE:ttiom> --timeout 3600
                 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                 LABEL model TIMEOUT 3600 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
endif()
