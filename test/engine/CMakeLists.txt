# SPDX-License-Identifier: Apache-2.0

# The passkey prompt generator (LONG-CONTEXT), shared by the host case and engine_128k.
add_library(ttiom_engine_passkey STATIC support/passkey.cpp support/passkey.hpp)
target_link_libraries(ttiom_engine_passkey PUBLIC libttiom)

# The engine's tests (002-ENGINE/ENGINE): one executable, one ctest entry host_engine_<part> per part's suite.
add_executable(test_engine
        test_breakdown.cpp
        test_codec.cpp
        test_config.cpp
        test_device_backend.cpp
        test_engine_process.cpp
        test_engine_protocol.cpp
        test_engine_requests.cpp
        test_engine_score.cpp
        test_engine_sessions.cpp
        test_memory_ledger.cpp
        test_scheduler.cpp
        test_fake_backend.cpp
        test_foreign_output.cpp
        test_passkey.cpp
        test_engine_passage.cpp
        test_engine_batch_host.cpp
        support/batch_run.hpp
        support/engine_harness.hpp
        support/forwarding.hpp
        support/strict.hpp
        support/passage.hpp
)

# The codec tests use TOKENIZER's tiny vocabulary (test/tokenizer/tiny_gguf.hpp includes tokenizer/unicode.h);
# test_device_backend.cpp's make_backend cases moe/adapters.hpp and the loader fixtures (loader_test.hpp).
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
ttiom_add_test(NAME host_engine_protocol COMMAND test_engine --test-suite=protocol LABEL host)
ttiom_add_test(NAME host_engine_score COMMAND test_engine --test-suite=score LABEL host)
ttiom_add_test(NAME host_engine_device COMMAND test_engine --test-suite=device LABEL host)
# Its make_backend cases open the loader fixtures' Model Directories.
set_tests_properties(host_engine_device PROPERTIES FIXTURES_REQUIRED loader_fixtures)
ttiom_add_test(NAME host_engine_process COMMAND test_engine --test-suite=process LABEL host)
# Alone under ctest -j: wall-clock bounds (exit within 2-3 s, cancel within 100-150 ms).
set_tests_properties(host_engine_process host_engine_protocol host_engine_requests PROPERTIES RUN_SERIAL TRUE)
# build/ttiom on symlinks to $TTIOM_MODEL_DIR's files without the Coded Pack: it reads only the real model's manifest and
# fails at step model_dir, before the device; and on the real directory with memory.cap_mib=1024, which fails at step
# memory, also before the device (no lock, ≈ 1 s). Host like host_engine_passkey. A suite of its own, because
# host_engine_process runs without the model.
ttiom_add_test(NAME host_engine_startup COMMAND test_engine --test-suite=startup LABEL host NEEDS TTIOM_MODEL_DIR)
# The host memory ledger (docs/architecture.md § 10.8): pure, but read_memory_limits' one smoke case.
ttiom_add_test(NAME host_engine_memory COMMAND test_engine --test-suite=memory LABEL host)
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
# 28.7 s of device time (2026-11-18, Coded Form; load 10.6 at start, 7.0 at end, I/O full avg60 0.0 at start, 10.4 at
# end; warm kernel cache; the first run of the day took 91.0 s, I/O full avg60 1.0 to 42.7 from the run's own model
# reads), 2.8 MiB written (2.4 MiB of it tt-metal's logs), by the accounting of 002-ENGINE/TEST-WRITES-TTMETAL-LOGS.
ttiom_add_test(NAME engine_startup COMMAND test_engine_model --test-case=startup
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_smoke$'
# Two build/ttiom runs: 56.4 s of device time (2026-11-18, Coded Form; runs of 28.2 and 27.9 s; load 1.0 at start,
# 2.6 at end, I/O full avg60 27.7 at start and 27.6 at end, from model reads; warm kernel cache), 5.1 MiB written
# (2.0 MiB of it tt-metal's logs), same accounting.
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
# 187.5 s of device time (2026-11-18, Coded Form; runs of 96.4, 57.7 and 33.1 s, startups of 35-36 s, cold kernel
# compiles at the new shapes; ready kv_mib 331.74, cache_slots 840; run 3: 50 slots, 1 in layer 1; load 2.4 at
# start, 4.6 at end, I/O full avg60 24 at start, 23 at end from model reads), 2.6 MiB written: 0 by the case,
# 2.6 MiB of tt-metal's logs, besides a cold compile's 102.1 MiB of temporaries and 70.0 MiB of its kernel cache.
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
# 544.5 s of device time (2026-11-18, Coded Form; startup 21 s, ready kv_mib 728.65, cache_slots 817; warm kernel
# cache; load 2.8 at start, 15.7 at end, I/O full avg60 14.4 at start, 0.00 at end), 5.4 MiB written by the case,
# 5.9 MiB of tt-metal's logs, 0 MiB of its kernel cache (a cold run on 2026-11-17 wrote 56.4 MiB to it and 81.2 MiB of
# kernel-compile temporaries).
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
# 1820 s of device time (2026-11-18, Coded Form; engines A 585 s, B0 604 s, B1 630 s, each under 22.5 min;
# cache_slots 817 in all three; load 10.4 at start, 13.6 at end, I/O full avg60 0.0 at start and end), 14.8 MiB
# written by the case, 5.8 MiB of tt-metal's logs, 0 MiB of its kernel cache (warm; a cold run on 2026-11-17 wrote
# 19.1 MiB to it and 40.6 MiB of kernel-compile temporaries). Over 22.5 min as a whole (docs/TESTING_MANUAL.md § Recorded exceptions).
ttiom_add_test(NAME batch_repro COMMAND test_engine_model --test-case=batch_repro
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
