# SPDX-License-Identifier: Apache-2.0

# The reader's tests (005-SSD-STREAMING/HOST-TIER/READER): temp files under TMPDIR, a fake sysfs tree and the part-I/O
# hook; no device, no model.
add_executable(test_reader
        reader_test.hpp
        test_calibration.cpp
        test_disks.cpp
        test_reader.cpp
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

ttiom_add_test(NAME host_reader COMMAND test_reader LABEL host)
