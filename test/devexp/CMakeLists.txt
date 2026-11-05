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
# ~11 s quiet (15 s at load 17): the 1,000-call case takes ~4.8 s quiet, 5.9 s at load 18 (eager calls at ~0.3 ms
# of host dispatch per op; Acceptance 4 asks for >= 1,000 calls).
ttiom_add_test(NAME devexp_device COMMAND test_devexp --test-suite=device LABEL device NEEDS TTIOM_DATA_DIR)
# DENSE's 2,048-row prefill chunk (Acceptance 1, prefill) on two layers: 14.3 s quiet (22 s at load 18), most of it
# the host emulation (~860 GMAC); writes nothing but tt-metal's kernel cache:
#   scripts/device-run --device --timeout 1350 -- ctest --test-dir build -R '^devexp_long$'
ttiom_add_test(NAME devexp_long COMMAND test_devexp --test-suite=long LABEL long TIMEOUT 810 LOCKS device
               NEEDS TTIOM_DATA_DIR)

# The real Device Pack and the golden sets s1 and s2 (Acceptance 5, 6); each exits 77 while the Model Directory has
# no manifest.json. Each reads ~0.9 GB per 33 experts from the SSD and holds up to ~5 GB of unpacked weights; they
# write nothing but tt-metal's kernel cache. Run each as its own job:
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_model$'
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_full_a$'
#   scripts/device-run --device --ram --timeout 1350 -- ctest --test-dir build -R '^devexp_full_b$'
ttiom_add_test(NAME devexp_model COMMAND test_devexp --test-suite=model --test-case=model:*
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME devexp_full_a COMMAND test_devexp --test-suite=model "--test-case=full a*"
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME devexp_full_b COMMAND test_devexp --test-suite=model "--test-case=full b*"
               LABEL model TIMEOUT 1800 LOCKS device ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
