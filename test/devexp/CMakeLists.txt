# SPDX-License-Identifier: Apache-2.0

# DEVEXP's tests (002-ENGINE/DEVEXP): one executable, a test suite per label.
add_executable(test_devexp
        devexp_test.cpp
        devexp_test.hpp
        test_devexp_device.cpp
        test_devexp_host.cpp
        test_devexp_model.cpp
)

# The host cases of the pick tables (src/devexp/tables.hpp).
target_include_directories(test_devexp
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_devexp
    PRIVATE
        ttiom_devexp_testkit
        ttiom_dense_test_support
)

# The BFP packers open the cluster for the L1 alignment; the mock cluster keeps the host suite off the device (as
# host_convert_bfp_pack).
ttiom_add_test(NAME host_devexp COMMAND test_devexp --test-suite=host LABEL host NEEDS TTIOM_DATA_DIR)
set_tests_properties(host_devexp PROPERTIES
    ENVIRONMENT TT_METAL_MOCK_CLUSTER_DESC_PATH=${PROJECT_SOURCE_DIR}/test/data/convert/blackhole_P150.yaml
)
# On Coded Form (004-IQUANTS/CODED-FFN): 4.5 s (Quickcheck -R, load 2.3-11, io full avg60 0.3-0.7); its longest case
# (decode, 0 to 6 picks) 1.6 s.
ttiom_add_test(NAME devexp_device COMMAND test_devexp --test-suite=device LABEL device NEEDS TTIOM_DATA_DIR)
# DENSE's 2,048-row prefill chunk (Acceptance 1, prefill) on two layers of Coded Form slots: 13.9 s (load 2.8-7.7, io
# full avg60 3.5-3.7; 14.3 s quiet and 22 s at load 18 on Native Form), most of it the host emulation (~860 GMAC); peak
# RSS 1.0 GB; writes 0.3 MB besides tt-metal's kernel cache and logs (a cold run: 11 MB of cache, 15 MB of kernel
# compile temporaries, 0.3 MB of logs):
#   scripts/device-run --device --timeout 1350 -- ctest --test-dir build -R '^devexp_long$'
ttiom_add_test(NAME devexp_long COMMAND test_devexp --test-suite=long LABEL long TIMEOUT 810 LOCKS device
               NEEDS TTIOM_DATA_DIR)

# HotExpertFfn on the real Coded Pack and the golden sets s1 and s2 (Acceptance 5, 6; 004-IQUANTS/CODED-FFN), per-call
# PCC >= 0.9995 and rel L2 <= 0.03, the per-pick bound 0.05 in every layer; each exits 77 while the Model Directory has
# no manifest.json or no coded-pack.gguf. Measured 2026-11-18 (load 2.8-9.4, io full avg60 3.4-4.8, warm kernel cache):
# devexp_model 88 s, devexp_full_a 36 s, devexp_full_b 30 s; peak RSS 5.4-6.1 GB. Each reads the picked experts'
# Coded Form pages (18.8 MB per expert) and writes nothing but tt-metal's kernel cache and logs (0.3-1.9 MB, the logs;
# a cold first run also compiles mxfp4_matmul's programs, ~70 MB of cache). Run each as its own job:
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_model$'
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_full_a$'
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_full_b$'
ttiom_add_test(NAME devexp_model COMMAND test_devexp --test-suite=model --test-case=model:*
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME devexp_full_a COMMAND test_devexp --test-suite=model "--test-case=full a*"
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME devexp_full_b COMMAND test_devexp --test-suite=model "--test-case=full b*"
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
# The losslessness of the Coded Form decode on whole real matrices: gate, up and down of experts 0 and 1 in layers 0
# and 9, read back through mxfp4_matmul with unit rows, bitwise against the host decode of the Coded Pack's pages.
# 3.7 s (load 2.8, io full avg60 3.4-3.7), peak RSS 0.4 GB, writes 0.2 MB besides tt-metal's kernel cache and logs.
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_lossless$'
ttiom_add_test(NAME devexp_lossless COMMAND test_devexp --test-suite=model "--test-case=lossless*"
               LABEL model TIMEOUT 450 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
