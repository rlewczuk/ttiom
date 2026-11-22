# SPDX-License-Identifier: Apache-2.0

# The reader (005-SSD-STREAMING/HOST-TIER/READER), part of libttiom: it reads through LOADER's io::DirectReader.
target_sources(libttiom
    PRIVATE
        calibration.cpp
        calibration.hpp
        choice.cpp
        choice.hpp
        disks.cpp
        disks.hpp
        reader.cpp
        replica_check.hpp
        replicas.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/reader/reader.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/reader/replicas.hpp
)
