# SPDX-License-Identifier: Apache-2.0

add_subdirectory(support)

# MOE's host tests (002-ENGINE/MOE/STEP): MoeStep over fakes of its seams (src/moe/testing.hpp).
add_executable(test_moe_step_host
        fakes.cpp
        fakes.hpp
        test_moe_miss.cpp
        test_moe_step_host.cpp
        test_moe_waves.cpp
)

# src/moe/testing.hpp and its seams.
target_include_directories(test_moe_step_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_moe_step_host
    PRIVATE
        ttiom_test_main
        libttiom
)

# placement_test.hpp's ProfileFile; its scratch_dir() is not used.
target_compile_definitions(test_moe_step_host PRIVATE TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch")

ttiom_add_test(NAME moe_step_host COMMAND test_moe_step_host LABEL host)

# MoeStep's waves on HOST-FORM's real IQ2_XS kernel over test/host's synthetic records (≈ 1.4 GB of RAM, a Host Cache
# region of ≤ 8 slots, lock off; nothing written): all resident, all Offline in waves, lingering hits, 3 arrival
# orders, bit for bit. Exits 77 on a CPU without the kernel's instruction sets; a mark never set would hang the job.
add_executable(test_moe_waves_kernel
        fakes.cpp
        fakes.hpp
        test_moe_waves_kernel.cpp
)
target_include_directories(test_moe_waves_kernel
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(test_moe_waves_kernel
    PRIVATE
        ttiom_host_records
        ttiom_test_main
        libttiom
)
target_compile_definitions(test_moe_waves_kernel PRIVATE TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch")
ttiom_add_test(NAME moe_waves_kernel COMMAND test_moe_waves_kernel LABEL host TIMEOUT 60)

# The device case of MoeStep with real stages at two layers: a forced mixed placement, no allocation inside a step,
# and no buffer in a capture's transients; exits 77 while $TTIOM_MODEL_DIR holds no manifest.json.
# 14.6-16.4 s (load 7.0-11.6, io full avg60 1.1-5.5, 2026-11-18; the 100-row chunk's graph dram peak 82 MiB,
# 85983232 B, against the 600 MiB transient reserve). Its three 2-layer opens and the Open case's initial load read the
# model files with O_DIRECT, so a saturated test disk slows them several-fold: on the retired Native Form path, 80 s with
# 6 direct readers (io full avg60 48-66), and killed at 180 s once at io full avg60 ~78 (opens 41 s and 53 s). TIMEOUT 450
# holds it under such load.
add_executable(test_moe_device
        test_moe_device.cpp
)

target_include_directories(test_moe_device
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_moe_device
    PRIVATE
        ttiom_moe_testkit
)

ttiom_add_test(NAME moe_device COMMAND test_moe_device LABEL device TIMEOUT 450 NEEDS TTIOM_MODEL_DIR)
# tt-metal's trace allocation tracker: an offender of the transients check then prints its allocation context.
set_property(TEST moe_device APPEND PROPERTY ENVIRONMENT_MODIFICATION TT_METAL_TRACE_ALLOC_TRACKING=set:1)

# MoeStep's hook phases called directly at dense-fast's layers on golden s2's rows and REF-ISTA's dumps, under the
# forced placements all Hot, mixed and all Cold, and budget 0 against all Cold bit for bit (002-ENGINE/MOE/DIRECT).
# Exits 77 while $TTIOM_MODEL_DIR holds no manifest.json. 135 s (load 8.4 -> 9.8, io full avg60 1.8 -> 6.9,
# 2026-11-21; all Hot 106 s on 2026-11-18, of it the emulation's threaded decode and sums 75 s), peak RSS 21.8 GB.
# Writes nothing but tt-metal's kernel cache and logs; reads the Coded Pack's picked experts and the Host Pack
# (mapped). Run as its own job:
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^moe_direct$'
add_executable(test_moe_direct
        test_moe_direct.cpp
)

target_link_libraries(test_moe_direct
    PRIVATE
        ttiom_moe_testkit
        ttiom_devexp_testkit
)

ttiom_add_test(NAME moe_direct COMMAND test_moe_direct
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)

# DENSE's PerLayer driver at dense-fast's layers on golden s2's three schedules, with a MoeStep serving the MoE phases
# of the layer under test (LayerForwardHook), under the forced placements all Hot, mixed and all Cold: the picks and
# gate weights at L bitwise the same under all three, every call at L to the MoeStep, and ffn.out against the golden
# one printed (002-ENGINE/MOE/LAYERS). Exits 77 while $TTIOM_MODEL_DIR holds no manifest.json. 144 s (load 9.8 ->
# 20.8, io full avg60 6.9 -> 1.2, 2026-11-21; 27 stacks, each ≤ 3 s open, ≤ 4 s initial load, ≤ 1.1 s of
# schedules), peak RSS 18.4 GB. Writes nothing but tt-metal's kernel cache and logs; reads the Device Pack's dense
# tensors, the Coded Pack's experts and the Host Pack (mapped). Run as its own job:
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^moe_layers$'
add_executable(test_moe_layers
        test_moe_layers.cpp
)

# src/dense/testing.hpp: the stack opened with a RefEngramHook (MoeStack passes Engram null).
target_include_directories(test_moe_layers
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_moe_layers
    PRIVATE
        ttiom_moe_testkit
)

ttiom_add_test(NAME moe_layers COMMAND test_moe_layers
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)

# Reproducible Mode bitwise across two processes and HOSTEXP pool sizes (002-ENGINE/MOE/REPRO): the binary re-runs
# itself as the child of `fast` and `full`. moe_repro_compare: the digest comparison on hand-written digests;
# moe_repro_pools: the clamp of the wanted pools to the affinity's CPUs.
add_executable(test_moe_repro
        test_moe_repro.cpp
)

# src/dense/testing.hpp: the fast layers' stack opened with a RefEngramHook.
target_include_directories(test_moe_repro
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_moe_repro
    PRIVATE
        ttiom_moe_testkit
)

ttiom_add_test(NAME moe_repro_compare COMMAND test_moe_repro --test-case=compare LABEL host)
ttiom_add_test(NAME moe_repro_pools COMMAND test_moe_repro --test-case=pools LABEL host)

# moe_repro_fast: MoeStep's routed.out at dense-fast's layers on s2's three schedules (DENSE's PerLayer, MoeStep at
# L), budgets "auto" and 0, pools 1, 8 and 16; moe_repro_full: all 40 layers, s2's prompt then 32 greedy tokens'
# logits and ids, budgets "auto" and 0, pools 8 and 16. Each: two processes, every record bitwise equal per budget
# across processes and pools, and per configuration "auto" both Hot and Cold picks, budget 0 none Hot. A pool larger
# than the affinity's CPUs besides 0 and 1 is clamped to them, or skipped if that repeats a pool, each printed. Exit 77
# while $TTIOM_MODEL_DIR holds no manifest.json or no pool is left.
# moe_repro_fast: 342.9 s (load 7.9 -> 3.8, io full avg60 up to 47 from its own reads, 2026-11-21; 414.8 s at load
# 20.8 -> 15.5), per configuration 4-5.4 s open, 24-26 s "auto" initial load (1521 Coded Form experts), 6-27 s of
# schedules (pool 1 the slowest), peak RSS 19.3 GB.
# moe_repro_full: 287.6-304.8 s (load 6.4-8.8, io up to 47 from its own reads, 2026-11-21; old build: 297.4 s),
# per configuration 11-13 s open, 15.4 s "auto" load (966 experts), 5-17 s run, peak RSS 77.8 GB. Each writes two
# digests under TMPDIR (< 1 MiB, removed on a pass) and tt-metal's kernel cache and logs. Run each as its own job:
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^moe_repro_fast$'
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^moe_repro_full$'
# TTIOM_MOE_REPRO_CONFIGS (a comma list of auto, 0, auto:<pool> or 0:<pool>) narrows the configurations.
ttiom_add_test(NAME moe_repro_fast COMMAND test_moe_repro --test-case=fast
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)
ttiom_add_test(NAME moe_repro_full COMMAND test_moe_repro --test-case=full
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)

# The Epic's acceptance items 6 and 7 on 40-layer stacks with the "auto" budget (002-ENGINE/MOE/TIMING). Both exit 77
# while $TTIOM_MODEL_DIR holds no manifest.json; peak RSS 76 GB (overlap) and 98 GB (initial_load), mostly the
# mapped Host Pack. Besides tt-metal's kernel cache (0 warm), each writes tt-metal's generated/ logs, on a line of
# their own (docs/TESTING_MANUAL.md § Test disk writes): ~2.5 MiB per stack open, 40 layers' programs.
# - moe_overlap: Reproducible Mode decode after s2 with overlap = false, then with overlap; over the decode layer steps
#   with Hot and Cold picks (3660 per run), the median layer_ms with overlap saves ≥ 0.7 × the median min(device_ms,
#   cpu_ms). 101 s (1-min load 13.3 → 5.0, io full avg60 10.5 → 23.5, 2026-11-21; margin on 2026-11-18 0.29 ms:
#   layer_ms 3.173 → 2.322,
#   min(device_ms, cpu_ms) 0.799); two routing traces of ~0.8 MB each under TMPDIR, removed on a pass (~1.7 MiB of
#   its own; its logs ~5.3 MiB).
# - moe_initial_load: requests during load_initial_experts(wait = false), pool 24 (clamped to the affinity's CPUs
#   besides 0 and 1) and a slower Promotion pipeline (162 decode steps during the 27 s load of 926 Coded Form
#   experts): residency changing only in begin, no failed load, no step over 30 s.
#   116-182 s under other Workers' load bursts (load up to 50, 2026-11-21; old build: 130-167 s in paired runs, one
#   of which failed its 30 s step bound at load 27): load-sensitive on both builds; no file of its own (0 B; its
#   logs ~2.6 MiB).
# Run each as its own job:
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^moe_overlap$'
#   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^moe_initial_load$'
add_executable(test_moe_timing
        test_moe_timing.cpp
)

target_link_libraries(test_moe_timing
    PRIVATE
        ttiom_moe_testkit
)

ttiom_add_test(NAME moe_overlap COMMAND test_moe_timing --test-case=overlap
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)
ttiom_add_test(NAME moe_initial_load COMMAND test_moe_timing --test-case=initial_load
               LABEL model TIMEOUT 1350 LOCKS device ram NEEDS TTIOM_DATA_DIR TTIOM_MODEL_DIR)
