# SPDX-License-Identifier: Apache-2.0

# The Model Directory readers, part of libttiom. Each loader part adds its sources here.
target_sources(libttiom
    PRIVATE
        engram_file.cpp
        gguf.cpp
        io.cpp
        checksum.cpp
        device_pack.cpp
        ista.cpp
        model_dir.cpp
        coded_pack.cpp
        host_pack.cpp
        ttiom_gguf.cpp
        ttiom_gguf.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/coded_pack.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/engram_file.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/host_pack.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/error.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/gguf.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/io.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/checksum.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/device_pack.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/ista.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/model_dir.hpp
)
# xxhash.h, included by checksum.cpp only; SYSTEM hides its warnings.
target_include_directories(libttiom SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xxhash)
