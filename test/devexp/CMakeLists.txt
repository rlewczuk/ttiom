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
# Both forms (004-IQUANTS/CODED-FFN): 7.7 s (Quickcheck -R, load 1.9-3.3, io full avg60 1.0-2.5), the Coded half's
# cases ~3.2 s; its longest case (decode, 0 to 6 picks, Native) ~1.5 s.
ttiom_add_test(NAME devexp_device COMMAND test_devexp --test-suite=device LABEL device NEEDS TTIOM_DATA_DIR)
# DENSE's 2,048-row prefill chunk (Acceptance 1, prefill) on two layers: 14.3 s quiet (22 s at load 18), most of it
# the host emulation (~860 GMAC); writes nothing but tt-metal's kernel cache and logs:
#   scripts/device-run --device --timeout 1350 -- ctest --test-dir build -R '^devexp_long$'
ttiom_add_test(NAME devexp_long COMMAND test_devexp --test-suite=long LABEL long TIMEOUT 810 LOCKS device
               NEEDS TTIOM_DATA_DIR)

# The real Device Pack and the golden sets s1 and s2 (Acceptance 5, 6); each exits 77 while the Model Directory has
# no manifest.json. Each reads ~0.9 GB per 33 experts from the SSD and holds up to ~5 GB of unpacked weights; they
# write nothing but tt-metal's kernel cache and logs. Run each as its own job:
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_model$'
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_full_a$'
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_full_b$'
ttiom_add_test(NAME devexp_model COMMAND test_devexp --test-suite=model --test-case=model:*
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME devexp_full_a COMMAND test_devexp --test-suite=model "--test-case=full a*"
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME devexp_full_b COMMAND test_devexp --test-suite=model "--test-case=full b*"
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)

# CodedHotExpertFfn on the Coded Pack (004-IQUANTS/CODED-FFN), the same cases and per-call bounds, the per-pick bound
# 0.05 in every layer; each also exits 77 without coded-pack.gguf. Measured 2026-11-17 (load 1-9, io full avg60 2-4.3,
# warm kernel cache): coded_model 94 s, coded_full_a 38 s, coded_full_b 33 s; peak RSS 5.4-6.1 GB; each reads the
# picked experts' Coded Form pages (18.8 MB per expert) and writes nothing but tt-metal's kernel cache and logs
# (0.3-1.9 MB, the logs; a cold first run also compiles mxfp4_matmul's programs, ~70 MB of cache). Run each as its own
# job:
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_coded_model$'
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_coded_full_a$'
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_coded_full_b$'
ttiom_add_test(NAME devexp_coded_model COMMAND test_devexp --test-suite=model "--test-case=coded model:*"
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME devexp_coded_full_a COMMAND test_devexp --test-suite=model "--test-case=coded full a*"
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME devexp_coded_full_b COMMAND test_devexp --test-suite=model "--test-case=coded full b*"
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
# The losslessness of the Coded Form decode on whole real matrices: gate, up and down of experts 0 and 1 in the
# first layer with a bfp4_b matrix and the first bfp8_b-only layer, read back through mxfp4_matmul with unit rows,
# bitwise against the host decode (and the Device Pack's bfp8_b pages). 3.9 s (load 1-8, io full avg60 0.8-4), peak
# RSS 0.4 GB, writes 0.2 MB besides tt-metal's kernel cache and logs.
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_coded_lossless$'
ttiom_add_test(NAME devexp_coded_lossless COMMAND test_devexp --test-suite=model "--test-case=coded lossless*"
               LABEL model TIMEOUT 450 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
