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
        test_properties.cpp
        test_retention.cpp
        test_speed.cpp
        test_sweep.cpp
        test_threads.cpp
)

target_link_libraries(test_prompt_cache
    PRIVATE
        ttiom_test_main
        ttiom_prompt_cache
)

ttiom_add_test(NAME host_prompt_cache COMMAND test_prompt_cache --test-suite-exclude=properties LABEL host)
# RetentionPolicy's properties (006-CACHE/RETENTION), 20 seeds x 2,000 operations in memory: 2.68 s and 0 B
# written (2026-11-28, load 17.3-32.9, I/O full avg60 4.3-10.8, not quiet).
ttiom_add_test(NAME host_prompt_cache_properties COMMAND test_prompt_cache --test-suite=properties LABEL host)
