# SPDX-License-Identifier: Apache-2.0

# The reader's tests (005-SSD-STREAMING/HOST-TIER/READER): temp files under TMPDIR, a fake sysfs tree and the part-I/O
# hook; no device, no model.
add_executable(test_reader
        reader_test.hpp
        test_calibration.cpp
        test_choice.cpp
        test_disks.cpp
        test_reader.cpp
        test_replicas.cpp
)

# src/ for the internal reader/disks.hpp and reader/calibration.hpp.
target_include_directories(test_reader
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_reader
    PRIVATE
        ttiom_test_main
        libttiom
)

# The calibration sweeps' window scales with the build's factor (test_calibration.cpp kSweepSeconds); suite replicas
# opens the mini Model Directory of the convert_mini_dir fixture (test_replicas.cpp).
target_compile_definitions(test_reader
    PRIVATE
        TTIOM_TEST_TIMEOUT_FACTOR=${TTIOM_TEST_TIMEOUT_FACTOR}
        TTIOM_CONVERT_MINI_DIR="${PROJECT_BINARY_DIR}/test/convert/mini"
)

ttiom_add_test(NAME host_reader COMMAND test_reader --test-suite-exclude=replicas LABEL host)
if(UV_EXECUTABLE)
  ttiom_add_test(NAME host_reader_replicas COMMAND test_reader --test-suite=replicas LABEL host)
  set_tests_properties(host_reader_replicas PROPERTIES FIXTURES_REQUIRED convert_mini_dir)
endif()
