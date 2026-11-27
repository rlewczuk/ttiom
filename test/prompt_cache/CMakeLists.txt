# SPDX-License-Identifier: Apache-2.0

# ttiom_prompt_cache's tests (006-CACHE/STORE): host only, nothing written to disk.
add_executable(test_prompt_cache
        support.hpp
        test_commit.cpp
        test_counters.cpp
        test_entries.cpp
        test_evict.cpp
        test_key.cpp
        test_lookup.cpp
        test_lower.cpp
        test_pool.cpp
        test_speed.cpp
        test_sweep.cpp
        test_threads.cpp
)

target_link_libraries(test_prompt_cache
    PRIVATE
        ttiom_test_main
        ttiom_prompt_cache
)

ttiom_add_test(NAME host_prompt_cache COMMAND test_prompt_cache LABEL host)
