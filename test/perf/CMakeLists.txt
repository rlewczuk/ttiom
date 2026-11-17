# SPDX-License-Identifier: Apache-2.0

# segment_profile (docs/PERF.md § Decode segments): the decode Traced Segments under tt-metal's device profiler, opt-in.
add_executable(test_segment_profile
        segment_profile.cpp
)

target_include_directories(test_segment_profile
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_segment_profile
    PRIVATE
        ttiom_dense_test_support
)

# The run's build type and source, for config.json; a build other than RelWithDebInfo refuses to measure.
target_compile_definitions(test_segment_profile
    PRIVATE
        TTIOM_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

# The profiled default selection (layers 0, 2, 20 and H; both modes): 97 s (2026-11-12, load 1.6-1.3, io full avg60
# 2.8-1.0; runner max RSS 5.1 GB); ~180 MB into its run directory under $TTIOM_TMP_DIR/segment-profile/ (run.tracy
# 161 MB, the report 19 MB; the summarizer, 21 s and 3.7 GB RSS, adds ~82 MB, 69 MB of it tracy_ops_data.csv),
# removed by hand.
# The first profiled run with a given --program-support compiles the profiler's kernels once (~1.2 GB into tt-metal's
# cache, ~1.5 GB of compiler temporaries). --profiler off: 20 s, 15 KB. --segments all (profiled): 242 s (2026-11-10,
# load 0.8-2.8, io 0.0), 500 MB (run.tracy 438 MB; the summarizer adds 42 MB).
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^segment_profile$' -V
#   TTIOM_SEGMENT_PROFILE_ARGS='--profiler off' scripts/device-run --device --ram --timeout 1350 -- \
#     ctest --test-dir build -R '^segment_profile$' -V
#   TTIOM_SEGMENT_PROFILE_ARGS='--segments all' (the same command as the profiled one)
ttiom_add_test(NAME segment_profile COMMAND test_segment_profile --tracy LABEL model TIMEOUT 1350 LOCKS device ram
               NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
# The fixed port keeps tracy-capture off other processes' Tracy clients; without TRACY_SYMBOL_OFFLINE_RESOLVE the
# runner crashes at exit while a capture is connected (docs/DEBUGGING.md § Tracy). A dropped-marker warning fails it.
set_property(TEST segment_profile APPEND PROPERTY ENVIRONMENT_MODIFICATION
             TRACY_PORT=set:8786 TRACY_SYMBOL_OFFLINE_RESOLVE=set:1)
set_tests_properties(segment_profile PROPERTIES FAIL_REGULAR_EXPRESSION "markers were dropped")

# opbench (docs/PERF.md § Op microbenchmarks): one op's configurations at the decode shapes, timed as trace replays;
# a tool run by hand, opt-in. It reads no model files; label model and both locks keep it out of every default run
# and alone on the machine.
add_executable(opbench
        opbench.cpp
        ${PROJECT_SOURCE_DIR}/test/ops/hc_reference.cpp
)

target_include_directories(opbench
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/test/dense
        ${PROJECT_SOURCE_DIR}/test/ops
)

target_link_libraries(opbench
    PRIVATE
        libttiom
        ttiom_devexp_testkit
)

target_compile_definitions(opbench
    PRIVATE
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)

# The whole table (281 benches): 25 s (2026-11-17, load 1.7-1.6, io full avg60 3.3-2.2, warm kernel cache); of it
# mxfp4_matmul/*'s 33: 12 s alone (the host pages and fp64 checks included).
# DRAM-SHARDED's 71 (the weight families, prefill at 2,048 rows included): 12 s. opbench writes no file of its own.
# The 2026-11-11 run (75 benches) was cold (the first compile of its ops' kernels): 170 MiB into tt-metal's kernel
# cache, 228 MiB of the compilers' temporaries under TMPDIR (removed at once), 0.6 MiB of tt-metal logs; a warm run
# writes the logs only. mxfp4_matmul/* add 14 programs to a cold compile.
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^opbench$' -V
#   TTIOM_OPBENCH_ARGS='w1/*' scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^opbench$' -V
ttiom_add_test(NAME opbench COMMAND opbench LABEL model TIMEOUT 1350 LOCKS device ram)
