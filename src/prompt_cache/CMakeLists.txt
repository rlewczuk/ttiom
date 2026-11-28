# SPDX-License-Identifier: Apache-2.0

# The Prompt Cache's in-process store (006-CACHE/STORE): keys, Cache Blocks, Restore Points, Entries, lookup and the
# host pool, and the SSD Tier's files (006-CACHE/SSD-STORE). Host only, C++ standard library, POSIX file calls and
# third_party/xxhash only, linking nothing.
add_library(ttiom_prompt_cache STATIC
        key.cpp
        key_detail.hpp
        retention.cpp
        ssd.cpp
        ssd_format.cpp
        ssd_format.hpp
        store.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/prompt_cache/key.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/prompt_cache/retention.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/prompt_cache/ssd.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/prompt_cache/store.hpp
)

target_include_directories(ttiom_prompt_cache
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
# xxhash.h, included by key.cpp and ssd_format.cpp only; SYSTEM hides its warnings.
target_include_directories(ttiom_prompt_cache SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xxhash)
