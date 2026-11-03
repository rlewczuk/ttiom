# SPDX-License-Identifier: Apache-2.0

# The Model Directory readers, part of libttiom. Each loader part adds its sources here.
target_sources(libttiom
    PRIVATE
        engram_file.cpp
        gguf.cpp
        io.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/engram_file.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/error.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/gguf.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/loader/io.hpp
)
