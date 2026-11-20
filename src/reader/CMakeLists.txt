# SPDX-License-Identifier: Apache-2.0

# The reader (005-SSD-STREAMING/HOST-TIER/READER), part of libttiom: it reads through LOADER's io::DirectReader.
target_sources(libttiom
    PRIVATE
        calibration.cpp
        calibration.hpp
        disks.cpp
        disks.hpp
        reader.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/reader/reader.hpp
)
