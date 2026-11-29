# SPDX-License-Identifier: Apache-2.0

# The passkey prompt generator (LONG-CONTEXT), shared by the host case and engine_128k.
add_library(ttiom_engine_passkey STATIC support/passkey.cpp support/passkey.hpp)
target_link_libraries(ttiom_engine_passkey PUBLIC libttiom)

# The engine's tests (002-ENGINE/ENGINE): one executable, one ctest entry host_engine_<part> per part's suite.
add_executable(test_engine
        test_breakdown.cpp
        test_engine_cache_commands.cpp
        test_cache_lookup.cpp
        test_codec.cpp
        test_config.cpp
        test_device_backend.cpp
        test_host_form_mini.cpp
        test_engine_process.cpp
        test_engine_protocol.cpp
        test_engine_grammar.cpp
        test_engine_cache_restore.cpp
        test_engine_cache_ssd.cpp
        test_engine_cache_break.cpp
        test_engine_render_check.cpp
        test_cache_dump.cpp
        test_engine_kv.cpp
        test_engine_prompt_cache.cpp
        test_engine_requests.cpp
        test_engine_score.cpp
        test_engine_sessions.cpp
        test_memory_ledger.cpp
        test_scheduler.cpp
        test_fake_backend.cpp
        test_foreign_output.cpp
        test_passkey.cpp
        test_watchdog.cpp
        test_engine_passage.cpp
        test_engine_batch_host.cpp
        support/batch_run.hpp
        support/engine_harness.hpp
        support/forwarding.hpp
        support/poll.hpp
        support/grammar.hpp
        support/strict.hpp
        support/passage.hpp
)

# The codec tests use TOKENIZER's tiny vocabulary (test/tokenizer/tiny_gguf.hpp includes tokenizer/unicode.h);
# test_device_backend.cpp's make_backend cases moe/adapters.hpp and the loader fixtures (loader_test.hpp), its
# device_kv_layout case the model's config.json (test/dense/dense_model_config.hpp).
target_include_directories(test_engine
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/dense
        ${PROJECT_SOURCE_DIR}/test/loader
)

target_link_libraries(test_engine
    PRIVATE
        ttiom_test_main
        libttiom
        ttiom_engine_passkey
        ttiom_grammar
        ttiom_prompt_cache
)

# The build-info case runs git in the source tree and checks the version against the project's; the process cases
# run build/ttiom and read docs/engine.md; the timeout factor scales requests' cancel-latency bound and
# cache_commands' Scale bounds.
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
ttiom_add_test(NAME host_engine_watchdog COMMAND test_engine --test-suite=watchdog LABEL host)
ttiom_add_test(NAME host_engine_requests COMMAND test_engine --test-suite=requests LABEL host)
ttiom_add_test(NAME host_engine_protocol COMMAND test_engine --test-suite=protocol LABEL host)
ttiom_add_test(NAME host_engine_grammar COMMAND test_engine --test-suite=grammar LABEL host)
ttiom_add_test(NAME host_engine_score COMMAND test_engine --test-suite=score LABEL host)
# The Backend's KV I/O seam (006-CACHE/KV-IO/KV-SEAM): sizes, KvReach, FakeBackend's KV I/O, TimedBackend.
ttiom_add_test(NAME host_engine_kv COMMAND test_engine --test-suite=kv LABEL host)
ttiom_add_test(NAME host_engine_prompt_cache COMMAND test_engine --test-suite=prompt_cache LABEL host)
# The Prompt Cache commands cache.stats, get, put and delete (006-CACHE/CACHE-COMMANDS).
ttiom_add_test(NAME host_engine_cache_commands COMMAND test_engine --test-suite=cache_commands LABEL host)
# 006-CACHE/ENGINE-RESTORE: the lookup and Session choice (pure, on a real Store), then the restore at admission on
# FakeBackend.
ttiom_add_test(NAME host_engine_cache_restore COMMAND test_engine --test-suite=cache_restore LABEL host)
# 006-CACHE/SSD-READS: the SSD Tier in the engine, FakeBackend over real files in a per-case temp dir.
ttiom_add_test(NAME host_engine_cache_ssd COMMAND test_engine --test-suite=cache_ssd LABEL host)
ttiom_add_test(NAME host_engine_cache_break COMMAND test_engine --test-suite=cache_break LABEL host)
# 006-CACHE/RENDER-CHECK/CHECK-ENGINE: cache.check_render on the Step Thread: compare, stale, point at D, dumps.
ttiom_add_test(NAME host_engine_render_check COMMAND test_engine --test-suite=render_check LABEL host)
# 006-CACHE/BREAK-LOG/BREAK-DUMPS: CacheDump's names, marked texts, files, queue and bounded diff.
ttiom_add_test(NAME host_engine_cache_dump COMMAND test_engine --test-suite=cache_dump LABEL host)
ttiom_add_test(NAME host_engine_device COMMAND test_engine --test-suite=device LABEL host)
# Its make_backend cases open the loader fixtures' Model Directories.
set_tests_properties(host_engine_device PROPERTIES FIXTURES_REQUIRED loader_fixtures)
# The step host_form in both forms and its ledger inputs, on the mini Model Directory without the Host Pack.
target_compile_definitions(test_engine PRIVATE TTIOM_CONVERT_MINI_DIR="${PROJECT_BINARY_DIR}/test/convert/mini")
# 006-CACHE/KV-IO/KV-BACKEND: a Session's KV saved and restored through TimedBackend(DeviceBackend), as app/main.cpp
# builds it (Reproducible Mode, context 16,384, the machine's config otherwise). The 5,000-id speed prompt's calls
# [0, 2,048), [2,048, R), [R, 5,000), 16 greedy ids and a 16-id score window; read_rows + read_point after the call
# ending at R, write_rows + restore into the target after an unrelated 3,000-id prompt, bitwise against the
# uninterrupted Session at R, with a few preconditions refused on the target first.
# engine_kv_roundtrip_<R>: one Session (Session 0 -> 0); engine_kv_roundtrip_four_<R>: four (Session 0 -> 2); R = 4,096
# and 4,095, an entry each so each process opens the model once for one R. Opt-in (the open alone is minutes); their
# fast default checks are dense_kv_io (device round trips and restore exactness), host_engine_kv (KvReach,
# FakeBackend) and host_engine_device's device_kv_layout case.
# Run each as its own job: set -a; . .cswd/machine.env; set +a; TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --wait 1800 --timeout 1200 -- ctest --preset model -R '^engine_kv_roundtrip_4096$'
# (likewise _4095, _four_4096, _four_4095).
# At memory.cap_mib 131,072 (the test's; ≈ 131 GB RSS, so never beside a build), 2026-11-28, warm kernel cache:
# engine_kv_roundtrip_4096 665 s of device time (load 29.2 -> 26.0, I/O full avg60 1.7 -> 3.7), _4095 662 s (2.6 -> 17.9,
# 5.1 -> 4.5), _four_4096 654 s (2.8 -> 20.6, 5.4 -> 3.8), _four_4095 661 s (19.1 -> 17.9, 3.5 -> 4.3); each the open and
# initial load ≈ 140 s plus ≈ 515 s for its R, most of it the prefill of Offline Experts' reads; each 5.2 MiB written
# (sessions 1) or 4.4 MiB (sessions 4), almost all of it tt-metal's logs. TIMEOUT 900 s: 35% over the slowest.
# Budget: each <= 15 min of device time, <= 16 MiB written.
add_executable(test_kv_roundtrip
        test_kv_roundtrip.cpp
)
target_include_directories(test_kv_roundtrip
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_kv_roundtrip
    PRIVATE
        ttiom_test_main
        libttiom
)
target_compile_definitions(test_kv_roundtrip PRIVATE TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
ttiom_add_test(NAME engine_kv_roundtrip_4096 COMMAND test_kv_roundtrip --test-case=kv_roundtrip_one_4096
               LABEL model TIMEOUT 900 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
ttiom_add_test(NAME engine_kv_roundtrip_4095 COMMAND test_kv_roundtrip --test-case=kv_roundtrip_one_4095
               LABEL model TIMEOUT 900 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
ttiom_add_test(NAME engine_kv_roundtrip_four_4096 COMMAND test_kv_roundtrip --test-case=kv_roundtrip_four_4096
               LABEL model TIMEOUT 900 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
ttiom_add_test(NAME engine_kv_roundtrip_four_4095 COMMAND test_kv_roundtrip --test-case=kv_roundtrip_four_4095
               LABEL model TIMEOUT 900 LOCKS device ram NEEDS TTIOM_MODEL_DIR)

# 006-CACHE/ENGINE-RESTORE: the Prompt Cache's exactness. Engine over make_device_backend in process (build/ttiom emits
# no logits), Reproducible Mode with prompt_cache.reproducible, sessions 2, context 4,096, memory.cap_mib 16,384,
# moe.host_fill false, prompt_cache.host.mib 256: A (BOS + passage.txt, 32 greedy ids), then in one write B_ref
# (Session 0 in place, tier device) and B_rest (Session 1 from the host Tier), both A's prompt + 31 restored; their 32
# ids, both Sessions' rows and rings, and the 16 x vocab fp32 score logits of 16 ids per Session bitwise equal. Its fast
# default check: host_engine_cache_restore's case of the same steps on FakeBackend.
# Run alone: set -a; . .cswd/machine.env; set +a; TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --wait 1800 --timeout 1200 -- ctest --preset model -R '^engine_cache_exact$'
# Budget: <= 10 min of device time, <= 16 MiB written. 348.8 s (2026-11-28; load 12.7 -> 4.5, not quiet; open 20.8 s,
# A's 1,064-token prefill and 32 ids 182.9 s, B_ref and B_rest 103.9 s; R 1,095 for both; B_rest's restore_ms 1.91,
# B_ref's 0.06), 0.5 MiB written by the case, besides tt-metal's logs (3.6 MiB), kernel cache (22.2 MiB) and a cold
# compile's temporaries (29.8 MiB), each on its own line; peak RSS 13.8 GiB. TIMEOUT 900 s: 2.6x the measured time.
add_executable(test_engine_cache_exact
        test_engine_cache_exact.cpp
        test_engine_cache_ssd_model.cpp
        test_engine_device_sets.cpp
)
target_include_directories(test_engine_cache_exact
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/engine
)
target_link_libraries(test_engine_cache_exact
    PRIVATE
        ttiom_test_main
        libttiom
)
target_compile_definitions(test_engine_cache_exact PRIVATE TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
ttiom_add_test(NAME engine_cache_exact COMMAND test_engine_cache_exact --test-case=cache_exact
               LABEL model TIMEOUT 900 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# 006-CACHE/DEVICE-SETS: the device Tier's extra KV set, in test_engine_cache_exact's executable (in process, for the
# parsed lines and staged writes). sessions 1, context 16,384, memory.cap_mib 16,384, moe.host_fill false,
# prompt_cache.host.mib 256: one open with prompt_cache.device.sessions 0 to `ready`, one with 1 running A (BOS + 511
# passage ids, 32 ids), B (64 unrelated ids, 8 ids) and A' (A + its ids + 200, 16 ids): ready's kv_mib is § 8.2.1's for
# 2 sets at 16K, cache_slots drop by at most ceil(dKV / 18,800,640) + 2, B takes set 1 and A' resumes in set 0 in place
# (tier device, cached_tokens 543). Its fast default checks: host_engine_sessions' running-cap and parking cases.
# Run alone: set -a; . .cswd/machine.env; set +a; TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --wait 1800 --timeout 1200 -- ctest --preset model -R '^engine_device_sets$'
# Budget: <= 10 min of device time, <= 16 MiB written. 356.9 s (2026-11-28; load 0.6 -> 18.0, I/O full avg60 4.1 -> 5.0;
# opens 17.2 and 17.9 s, A 165.3 s, B 55.3 s, A' 99.1 s; kv_mib 140.44 -> 208.61, cache_slots 803 -> 800; A' restore_ms
# 0.04), 3.4 MiB written by the case, besides tt-metal's logs (3.8 MiB), kernel cache (6.5 MiB) and a cold compile's
# temporaries (8.6 MiB), each on its own line; peak RSS 13.7 GiB. TIMEOUT 900 s: 2.5x the measured time.
ttiom_add_test(NAME engine_device_sets COMMAND test_engine_cache_exact --test-case=device_sets
               LABEL model TIMEOUT 900 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# 006-CACHE/SSD-READS: the SSD Tier on the device, in test_engine_cache_exact's executable. Reproducible Mode with
# prompt_cache.reproducible, sessions 1, context 8,192, prompt_cache.host.mib 256, a temp SSD dir under TMPDIR. Engine 1:
# A (BOS + 4,095 passage ids, 32 ids), a side Request, B (A + its ids + 16 ids) restored from the host Tier; engine 2: B
# queued before ready, restored from SSD at R 4,127: the same 32 ids, the 16 probe ids' score logits bitwise equal, and
# ssd_cache_bytes the restored files' sizes. Its fast default checks: host_engine_cache_ssd's restart and robustness
# cases on FakeBackend.
# Run alone: set -a; . .cswd/machine.env; set +a; TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --wait 1800 --timeout 1500 -- ctest --preset model -R '^engine_cache_ssd_restore$'
# Budget: <= 15 min of device time, <= 64 MiB written. 484.4 s (2026-11-29; load up to 16, not quiet; opens 17.8 and
# 17.7 s, A 212.2 s, engine 1's B 76.1 s, engine 2's B 90.1 s; R 4,127, restore_ms 3.9 host and 22.1 ssd;
# ssd_cache_bytes 18,456,576 = the files), ~47 MiB written by the case (both engines' SSD files and flushes), besides
# tt-metal's kernel cache (14.6 MiB) and logs (2.5 MiB), each on its own line. TIMEOUT 1200 s: 2.5x the measured time.
ttiom_add_test(NAME engine_cache_ssd_restore COMMAND test_engine_cache_exact --test-case=cache_ssd_restore
               LABEL model TIMEOUT 1200 LOCKS device ram NEEDS TTIOM_MODEL_DIR)

if(UV_EXECUTABLE)
  ttiom_add_test(NAME host_engine_form_mini COMMAND test_engine --test-suite=form_mini LABEL host)
  set_tests_properties(host_engine_form_mini PROPERTIES FIXTURES_REQUIRED convert_mini_dir)
endif()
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
        support/trace_facts.hpp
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
        TTIOM_PLACEMENT_SWEEP="$<TARGET_FILE:placement_sweep>"
)
add_dependencies(test_engine_model ttiom placement_sweep)

# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_startup$'
# The model runs go through run_engine at memory.cap_mib=16384 with moe.host_fill=false (support/model_run.hpp, the
# miss path; OFFLINE-MISS/ENGINE-CAPS) unless the case appends kDefaultCapAndFill, with the reason here.
# engine_startup keeps the default cap and fill: it checks the default cap's ledger (7 classes, the 150,309,363,712 B
# region); the small cap's start is the other entries'. 32.2 s of device time (2026-11-21; load 12.9 -> 9.7, I/O full
# avg60 1.6 -> 10.4; before: 32.0 s at load 10.7 -> 13.3; warm kernel cache; the run ends before the Host Cache fill
# does), 2.8 MiB written (2.4 MiB of it tt-metal's logs; 2026-11-18), by the
# accounting of 002-ENGINE/TEST-WRITES-TTMETAL-LOGS.
ttiom_add_test(NAME engine_startup COMMAND test_engine_model --test-case=startup
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_smoke$'
# Two build/ttiom runs at 16 GiB, no fill: 65.4 s of device time (2026-11-21; load 26.1 -> 16.0, I/O full avg60 0.2
# -> 8.9; 79.1 s at load 11.0 -> 38.6; a decode step ≈ 0.8 s with ≈ 92 demand reads; warm kernel cache); before, at the
# default cap, 65.2 s (2026-11-21, the fill beside the requests), 5.1 MiB written (2.0 MiB of it tt-metal's logs; 2026-11-18), same accounting.
ttiom_add_test(NAME engine_smoke COMMAND test_engine_model --test-case=smoke
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# MODEL: one score request of the passage's 1,064 tokens.
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_score$'
# Keeps the default cap and fill: at 16 GiB without the fill it took 567.9 s, 4.1x (2026-11-21; load 5.1 -> 22.7;
# score_ms 537 s, ≈ 8 s per 16-row Score Window reading its Offline Experts; ppl 1.066). 138.3 s of device time at
# the default (2026-11-21; load 10.6 -> 15.0, I/O full avg60 19.1 -> 8.4); before, 139.3 s (2026-11-21; load up to
# 15; startup and cache_loaded, then the score windows beside the Host Cache fill; ppl 1.08, the chapter is memorised), 6.4 MiB written (2026-11-08): 1.5 MiB by the case (its stdout
# lines), 2.6 MiB of kernel-compile temporaries, 2.3 MiB of
# tt-metal's logs, by the accounting before 002-ENGINE/ENGINE/TEST-WRITES-NEGATIVE-ENTRY, whose kernel-compile
# line also held build/ttiom's logs: these figures count the logs twice.
ttiom_add_test(NAME engine_score COMMAND test_engine_model --test-case=score
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# MODEL: one 16-token greedy request, then the learned profile read back.
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_learned$'
# At 16 GiB, no fill: 42.0 s of device time (2026-11-21; load 9.7 -> 5.1, I/O full avg60 10.4 -> 21.7; before, at
# the default cap, 45.6 s; warm kernel cache), 2.7 MiB written
# (2026-11-08): 0.4 MiB
# by the case (build/ttiom's writes besides its logs), 2.3 MiB of tt-metal's logs, by the accounting of
# 002-ENGINE/ENGINE/TEST-WRITES-NEGATIVE-ENTRY.
ttiom_add_test(NAME engine_learned COMMAND test_engine_model --test-case=learned
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# MODEL: A after host_cache_loaded, B cancelled as soon as its first prefill chunk is out, then C.
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_cancel$'
# Keeps the default cap and fill: at 16 GiB without the fill it took 435.1 s, +59 % (2026-11-21; load 22.7 -> 18.2;
# A's prefill 259.5 s, ≈ 65 s per 2,048-row chunk reading its Offline Experts). 279.6 s of device time at the default
# (2026-11-21; load 15.0 -> 25.9, I/O full avg60 8.4 -> 6.7); before, 273.2 s (2026-11-21; warm kernel cache; A's
# prefill 69.9 s, B's first chunk C 15.9 s, B's final 14.3 s after the cancel; load 11.8-12.9, I/O full avg60 1.4 at
# start, 4.9 at the end), 5.0 MiB written: 0.7 MiB
# by the case, 4.3 MiB of tt-metal's logs.
ttiom_add_test(NAME engine_cancel COMMAND test_engine_model --test-case=cancel
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# DEVICE-BACKEND: four staggered requests at sessions=4 × 16K, the 1,000-token one alone, then 32 × 128K under
# the slot floor (startup_failed).
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_sessions4$'
# Keeps the default cap and fill for time: at 16 GiB without the fill it passed in 629.0 s, +121 % (2026-11-21, a
# one-off run with kRun 1300 s; runs 468.3 s, 135.9 s, 24.8 s; load 7.1 -> 13.2, I/O full avg60 3.4 -> 11.4); at
# kRun 450 s run 1 is killed after 51 of a's 64 tokens. Before OFFLINE-MISS/LINGERING-HITS-RESERVE run 1 ended there in
# 74 s with "no reserve slot in its class to lease" (b's chunk found every slot of a class taken by its lingering hits,
# 2026-11-21). 284.3 s of device time at the default (2026-11-21; load 17.1 -> 10.6, I/O full avg60 12.1 -> 19.1);
# before, 307.3 s (2026-11-21; load up to 68 from other Workers; the Host Cache fill runs beside the requests;
# ready kv_mib 331.74, cache_slots 840; run 3: 50 slots, 1 in layer 1), 2.6 MiB written (2026-11-18): 0 by the case,
# 2.6 MiB of tt-metal's logs, besides a cold compile's 102.1 MiB of temporaries and 70.0 MiB of its kernel cache.
ttiom_add_test(NAME engine_sessions4 COMMAND test_engine_model --test-case=sessions4
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# MXFP4-KERNEL: host.form=mxfp4 at 16 GiB with the fill (≈ 11.6 GB, waited for), a 16-token prompt and 8 greedy
# tokens; the memory_ledger's one class of 18,800,640 B slots and no ISTA shard in /proc/<pid>/maps.
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 900 -- ctest --preset model -R '^engine_mxfp4$'
# Budget: ≤ 5 min of device time, < 1 MiB written by the case. 90.1 s of device time (2026-11-22; load 33.4 -> 30.1,
# I/O full avg60 27.1 -> 14.2, not quiet; fill 624 experts, 11.7 GB in 21.8 s; 641 slots of 18,800,640 B; warm kernel
# cache), 0.1 MiB written by the case, 2.4 MiB of tt-metal's logs.
ttiom_add_test(NAME engine_mxfp4 COMMAND test_engine_model --test-case=mxfp4
               LABEL model TIMEOUT 600 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# OFFLINE-SKIP: the skip rule on real routing; five build/ttiom runs: three Reproducible at the default cap and fill
# (Reproducible's tiers are static: the rule at budget 0 is bitwise the rule off), two live at 16 GiB without the
# fill (the demand bytes per decode token with and without skipping).
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --wait 1800 --timeout 1500 -- ctest --preset model -R '^engine_skip$'
# Budget: ≤ 15 min of device time, ≤ 8 MiB written by the case. 368.7 s of device time (2026-11-22; load 13.3 ->
# 12.4, I/O full avg60 10.2 -> 14.3, not quiet; runs A-C 86.7, 89.9, 89.5 s with the waited fill, D 45.6 s, E 56.6 s;
# A skipped 2,269 of 11,280 decode picks; D 418 MB of demand reads per decode token, E 806 MB; warm kernel cache).
# 15.2 MiB counted for the case: ≈ 0.6 MiB its own lines, the rest tt-metal's generated/ logs rewritten by each of the
# five processes (≈ 2.5 MiB each; the logs' estimate, 2.4 MiB, counts one set).
ttiom_add_test(NAME engine_skip COMMAND test_engine_model --test-case=skip
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# POLICY-IFACE: tier independence and Reproducible Mode for IQ2_XS (engine_tier_caps_mxfp4 is MXFP4's): three
# build/ttiom runs in Reproducible Mode (IQ2_XS on the Model Directory alone, the fill waited for) at caps of 64 GB,
# 128 GB and the cap key's default, auto (here 171,798,691,840 B from RLIMIT_MEMLOCK); sessions 2 at context_length
# 65536, so the generate prompt runs as part of a 32-row step, not a prefill chunk. The 64 GB one serves its score
# request (passage.txt's first 256 positions) and generate request (24 prompt tokens, 64 greedy) twice. Its fast default
# checks: moe_step_host's Reproducible fill wait and host_placement's static over capped budgets.
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv [TTIOM_TIER_TRACE_DIR=<dir>]
#   scripts/device-run --device --ram --wait 1800 --timeout 1500 -- ctest --preset model -R '^engine_tier_caps$'
# Budget: <= 15 min of device time, <= 16 MiB written by the case. 648.4 s of device time (2026-11-27; load 16.9 -> 4.5,
# I/O full avg60 10.0 -> 59.9, not quiet; 64 GB 339.9 s, Offline 45.7 %; 128 GB 150.0 s, 0.78 %; auto 158.1 s, 0;
# 13.9 MiB written by the case, 2.5 MiB of it tt-metal's logs). Before: 664.3 s of device time (2026-11-22; load 1.8 ->
# 5.8, I/O full avg60 6.6 -> 49.5, not quiet; 64 GB 338.7 s with the repeats, Offline 45.7 % of picks; 128 GB 164.6 s,
# Offline 0.78 % (its check: >= 0.5 %; the 64 GB cell's >= 1 %); auto 160.5 s, Offline 0; every fill's Results at tick
# 1; warm kernel cache; an earlier run the same day, 660.4 s, gave the same shares), 13.9 MiB written by the case (its
# three traces 1.4-2.1 MiB each, plus 2.5 MiB of tt-metal's logs per process).
ttiom_add_test(NAME engine_tier_caps COMMAND test_engine_model --test-case=tier_caps
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# POLICY-IFACE for MXFP4 (engine_tier_caps is IQ2_XS's): engine_tier_caps' cells and checks with host.form=mxfp4 over
# the three Replicas of TTIOM_REPLICA_DIRS (machine.env; the case fails when it is unset; on one 660p MXFP4 at 64 GB
# would pass the device hold). MXFP4 at auto keeps some picks Offline, so each cell checks a floor on the Offline share
# (64 GB >= 30 %, 128 GB >= 20 %, auto > 0), about half the shares measured.
# Run: export TTIOM_TEST_LOCK_WAIT=1800 TTIOM_DEVICE_WAIT=1800; set -a; . .cswd/machine.env; set +a;
#   TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv [TTIOM_TIER_TRACE_DIR=<dir>]
#   scripts/device-run --device --ram --wait 1800 --timeout 1500 -- ctest --preset model -R '^engine_tier_caps_mxfp4$'
# Budget: <= 15 min of device time, <= 16 MiB written by the case. 461.8 s of device time (2026-11-27;
# load 4.5 -> 12.7, I/O full avg60 59.9 -> 17.8, not quiet; 64 GB 227.3 s with the repeats, Offline 66.8 % of picks;
# 128 GB 121.9 s, 43.3 %; auto (171,798,691,840 B) 112.2 s, 30.7 %; every fill's Results at tick 1; the first run the
# same day, 471.7 s at load 26.4 -> 11.6, gave the same shares), 13.4 MiB written by the case (its three traces
# 1.2-2.0 MiB each, plus 2.5 MiB of tt-metal's logs).
ttiom_add_test(NAME engine_tier_caps_mxfp4 COMMAND test_engine_model --test-case=tier_caps_mxfp4
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# POLICY-TIERED/PROPERTIES: tiered live in the engine (reproducible=false, placement.policy=tiered) at a 64 GB cap,
# IQ2_XS, the shipped profile only; tier_caps' score and generate pair twice: once during the Host Cache fill, and
# again after host_cache_loaded (the first pair alone ends with the fill about half done). Checks: all four requests
# complete; every fill load (host_cache_loaded's experts + failed) has its Result in the trace, at a tick before its
# last; the ticks after that one have admit and host_evict; placement_sweep --mode recorded replays the trace with
# diverged_tick 0. Its fast default checks: host_placement_properties (the four properties, P4 the same replay) and
# host_placement.
# Run: export TTIOM_TEST_LOCK_WAIT=1800 TTIOM_DEVICE_WAIT=1800; set -a; . .cswd/machine.env; set +a;
#   TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv [TTIOM_TIER_TRACE_DIR=<dir>]
#   scripts/device-run --device --ram --wait 1800 --timeout 1500 -- ctest --preset model -R '^engine_tiered_cap$'
# Budget: <= 7.5 min of device time, <= 16 MiB written by the case. 237.3 s (2026-11-25; load 0.16 at the start, 13.6
# at the end from other Workers; I/O full avg60 0.02 -> 15.4; warm kernel cache): the fill's 6,112 loads (59.3 GB) took
# 173.0 s, host_cache_loaded at 188.6 s; 130 ticks, all 6,112 fill Results in by tick 66, after it 63 ticks with admit
# and 59 with host_evict; Offline 21.5 % of picks; host.bytes 60,554,227,712 B, floor 17, 589 slots; placement_sweep
# recorded diverged_tick 0. 6.6 MiB written by the entry (4.0 MiB of it by the case, 2.5 MiB of that tt-metal's logs;
# 0 B in tt-metal's cache) with the trace kept outside; without TTIOM_TIER_TRACE_DIR the 2.1 MB trace goes to the run
# dir too.
ttiom_add_test(NAME engine_tiered_cap COMMAND test_engine_model --test-case=tiered_cap
               LABEL model TIMEOUT 900 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# PREFILL-STREAM for MXFP4 (engine_prefill_stream_iq2_xs is IQ2_XS's): the MXFP4 Host Form at a 64 GB cap in
# Reproducible Mode, a 2,048-token prompt (one chunk step) and 64 greedy tokens, on one drive and on the three Replicas
# of TTIOM_REPLICA_DIRS (machine.env; the case fails when it is unset): the same ids, the chunk's demand bytes <= 1.02 x
# its streamed Offline bytes, the resident set unchanged by the chunk. Its fast default checks: moe_step_host's "MOE
# stream" cases and moe_waves_kernel's stream cases.
# Run: export TTIOM_TEST_LOCK_WAIT=1800 TTIOM_DEVICE_WAIT=1800; set -a; . .cswd/machine.env; set +a;
#   TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv scripts/device-run --device --ram --wait 1800 --timeout 1500 --
#   ctest --preset model -R '^engine_prefill_stream$'
# Budget: <= 15 min of device time, <= 64 MiB written by the case. 436.2 s (2026-11-27; load 8.0 -> 16.9, I/O full avg60
# 13.5 -> 10.3, not quiet; one drive 326.7 s, its chunk 101.3 s, 1.55 GB/s; three Replicas 109.1 s, chunk 25.3 s,
# 6.21 GB/s; demand / streamed Offline bytes 1.00 in both), 4.2 MiB written (3.8 MiB of it tt-metal's logs). Before:
# 519.1 s (2026-11-23; load 23.5 -> 50.1 from other Workers, I/O full avg60 25.2 -> 0.4, not quiet; one drive 364.1 s,
# its chunk 107.7 s, stream 1.49 GB/s; three Replicas 153.6 s, chunk 29.3 s, 5.96 GB/s; demand / streamed Offline bytes
# 1.00 in both; 64 equal ids), 4.4 MiB written (4.0 MiB of it tt-metal's logs).
ttiom_add_test(NAME engine_prefill_stream COMMAND test_engine_model --test-case=prefill_stream
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# PREFILL-STREAM for IQ2_XS (engine_prefill_stream is MXFP4's): engine_prefill_stream's cells and checks with
# host.form=iq2_xs; its Host Pack has two copies in TTIOM_REPLICA_DIRS' configuration (the Model Directory's and the
# SN3000's), the Coded Pack three.
# Run: export TTIOM_TEST_LOCK_WAIT=1800 TTIOM_DEVICE_WAIT=1800; set -a; . .cswd/machine.env; set +a;
#   TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv scripts/device-run --device --ram --wait 1800 --timeout 1500 --
#   ctest --preset model -R '^engine_prefill_stream_iq2_xs$'
# Budget: <= 15 min of device time, <= 64 MiB written by the case. 240.8 s (2026-11-27; load 6.2 ->
# 12.2, I/O full avg60 9.9 -> 20.1, not quiet; one drive 167.8 s, its chunk 42.4 s, 1.36 GB/s; the Replicas 72.6 s,
# chunk 16.0 s, 3.60 GB/s, the Host Pack's reads on its two copies only; demand / streamed Offline bytes 1.00 in both;
# 64 equal ids), 4.3 MiB written (3.9 MiB of it tt-metal's logs).
ttiom_add_test(NAME engine_prefill_stream_iq2_xs COMMAND test_engine_model --test-case=prefill_stream_iq2_xs
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# LAYER-SKIP: prefill.layer_skip's exactness. engine_layer_skip and engine_layer_skip_cuts run in process on MOE's kit
# (every Host Variant resident, Reproducible Mode, pool 16, chunk 2,048, one open with Config::layer_skip), feeding each
# chunk the engine's full_from with the model's tail T, a test-only T - 1, or 0 (the flag off); 64 greedy tokens per
# prompt. engine_layer_skip: the 8,192-token speed prompt at T, fresh, against off (ids, the last-row logits and every
# decode step's bitwise); the cut 2C + T - 1 off, at T (bitwise equal) and at T - 1 (differs); the speed prompt at T
# again on the rings the cuts left (bitwise as fresh). engine_layer_skip_cuts: C + T and the reversed prompt's 2C + T,
# off against on, equal ids. engine_layer_skip_stream: build/ttiom, MXFP4 at a 64 GB cap over the three Replicas, the
# fill waited for, Reproducible, the speed prompt: at prefill.sweep_tokens 2,048 off against prefill.layer_skip=true,
# equal ids, the prompt's demand bytes <= 1.02 x its streamed Offline bytes, fewer streamed Offline bytes with the key,
# prefill_skipped_rows 4,096 and 0; then on with sweep_tokens "auto" (16,384 here): one Prefill Sweep, 0 rows skipped,
# equal ids. Their fast default checks: host_engine_sessions' plan cases, host_engine_requests' full_from case,
# host_dense_tables' skip_layout and check_step cases, device_dense_runtime's hook calls of a skipped chunk,
# moe_step_host's layer-skip cases and devexp_device's grouped-row independence.
# Run each as its own job: export TTIOM_TEST_LOCK_WAIT=1800 TTIOM_DEVICE_WAIT=1800; set -a; . .cswd/machine.env;
#   set +a; TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv scripts/device-run --device --ram --wait 1800
#   --timeout 1500 -- ctest --preset model -R '^engine_layer_skip(_cuts|_stream)?$'
# Budget: each <= 15 min of device time, <= 16 MiB written. engine_layer_skip: 483.1 s (2026-11-25; load 15.7 -> 13.3,
# I/O full avg60 1.7 -> 1.6; open, fill and initial load 144 s; speed prompt at T 53.5 s, off 69.4 s; the cut off
# 58.6 s, at T 50.7 s, at T - 1 42.9 s; at T on stale rings 53.6 s), 5.1 MiB written (4.9 MiB of it tt-metal's logs).
# engine_layer_skip_cuts: 330.0 s (2026-11-25, head 3a18912; load 17.3 -> 15.6; open 141 s; C + T off 48.3 s, on
# 37.8 s; reversed 2C + T off 57.0 s, on 41.6 s; before: 320.3 s), 7.1 MiB written (4.9 MiB tt-metal's logs, 1.1 MiB a cold
# kernel compile). engine_layer_skip_stream: 487.4 s (2026-11-25, head 3a18912; load 15.6 -> 15.1, I/O full avg60
# 2.0 -> 7.8; off 195.8 s with prefill 113.3 s, on 169.1 s with prefill 85.9 s, streamed Offline bytes 699.2 GB ->
# 525.6 GB, demand bytes equal to them; on with the sweep 122.1 s with prefill 41.9 s, demand 204.1 GB; 64 equal ids),
# 0 B written by the case, besides tt-metal's logs (5.3 MiB), kernel cache (18.4 MiB) and a cold compile's temporaries
# (35.6 MiB), each on its own line.
add_executable(test_engine_layer_skip
        test_engine_layer_skip.cpp
)
target_include_directories(test_engine_layer_skip
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_engine_layer_skip
    PRIVATE
        ttiom_moe_testkit
)
target_compile_definitions(test_engine_layer_skip PRIVATE TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
ttiom_add_test(NAME engine_layer_skip COMMAND test_engine_layer_skip --test-case=layer_skip
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
ttiom_add_test(NAME engine_layer_skip_cuts COMMAND test_engine_layer_skip --test-case=layer_skip_cuts
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
ttiom_add_test(NAME engine_layer_skip_stream COMMAND test_engine_model --test-case=layer_skip_stream
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 21600 -- ctest --preset model -R '^engine_128k$'
# Keeps the default cap and fill, not run at 16 GiB: its 64 prefill chunks at ≈ 65 s each there (engine_cancel's
# 2,048-row chunk, 2026-11-21) would take ≈ 70 min of prefill alone.
# LONG-CONTEXT: one 130,022-token prefill at context_length 131072: 1718 s of device time (2026-11-08;
# prefill 1673 s, 78 tok/s; decode 2.6 tok/s; load 6.7-10.4, I/O full avg60 0.00-1.73; cold kernel compile
# at the new shapes), 529 MiB written: 0 by the case, 384 MiB of a cold kernel compile's temporaries,
# ~227 MiB of tt-metal's kernel cache, 3.1 MiB of its logs, same accounting. Over the 22.5 min device-job
# rule under its recorded exception (docs/TESTING_MANUAL.md § Recorded exceptions); its default checks are
# host_engine_passkey and host_engine_requests' 131,056-token case.
ttiom_add_test(NAME engine_128k COMMAND test_engine_model --test-case=128k
               LABEL model TIMEOUT 21600 LOCKS device ram NEEDS TTIOM_MODEL_DIR)

# BATCH/TESTS: the 32 committed prompts at sessions=32 × context_length 4096 (support/batch_run.hpp; default check
# host_engine_batch). batch_concurrent, batch_queue, batch_cancel and batch_repro keep the default cap and fill
# (test_engine_batch.cpp), not run at 16 GiB: each prompt (100-2,000 ids, 33,585 in all) is at least one chunk step,
# ≈ 65 s per 2,048-row chunk there (engine_cancel, 2026-11-21), so the prompts alone would take ≈ 25-35 min, over the
# 22.5-min device-job rule.
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram -- ctest --preset model -R '^batch_concurrent$'
# 656.5 s of device time (2026-11-21; load up to 82 from other Workers; the Host Cache fill runs beside the requests;
# ready kv_mib 728.65, cache_slots 817; warm kernel cache), 5.4 MiB written by the case (2026-11-18),
# 5.9 MiB of tt-metal's logs, 0 MiB of its kernel cache (a cold run on 2026-11-17 wrote 56.4 MiB to it and 81.2 MiB of
# kernel-compile temporaries).
ttiom_add_test(NAME batch_concurrent COMMAND test_engine_model --test-case=batch_concurrent
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram -- ctest --preset model -R '^batch_queue$'
# 506.3 s of device time (2026-11-21; load up to 76 from other Workers; the Host Cache fill runs beside the
# requests), 0 MiB written by the case (2026-11-15), 3.5 MiB of tt-metal's logs, besides 30.4 MiB of kernel-compile
# temporaries and 19.3 MiB of its kernel cache.
ttiom_add_test(NAME batch_queue COMMAND test_engine_model --test-case=batch_queue
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram -- ctest --preset model -R '^batch_cancel$'
# 457.5 s of device time (2026-11-21; load 14 to 17.5; the Host Cache fill runs beside the requests), 4.6 MiB written
# by the case (2026-11-15) (the kept stdout and stderr lines), 3.5 MiB of tt-metal's logs.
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
# 005-SSD-STREAMING/BATCH-STREAM: batch_repro at a 64 GB cap (IQ2_XS, Reproducible Mode, 32 Sessions, the Model
# Directory's drive alone), the prompts cut to 16 ids but two of 100, 16 tokens each; run A concurrent with a routing
# trace, B (two engines) and C (the default cap) one at a time. Its fast default check: host_engine_batch's
# "batch_repro_capped's body on the fake".
# Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv
#   scripts/device-run --device --ram --timeout 21600 -- ctest --preset model -R '^batch_repro_capped$'
# 1354.9 s of device time (2026-11-25; load 20.9 at start, 11.1 at end, I/O full avg60 up to 10.5; engines A 462 s,
# B0 347 s, B1 330 s, C 217 s in the first run of the day, 1357 s, each under 22.5 min; cache_slots 817; run A's
# trace 3.0 MB, Offline 45 % of its picks, the fill's Results at tick 1, nothing moved after), 16.3 MiB written by
# the case (the kept lines and the trace), 4.0 MiB of tt-metal's logs, 0 MiB of its kernel cache (warm). Over
# 22.5 min as a whole (docs/TESTING_MANUAL.md § Recorded exceptions).
ttiom_add_test(NAME batch_repro_capped COMMAND test_engine_model --test-case=batch_repro_capped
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
