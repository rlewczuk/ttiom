# SPDX-License-Identifier: Apache-2.0

# ttiom_prompt_cache's tests (006-CACHE/STORE): host only; only suite ssd writes files, under TMPDIR.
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
        ssd_support.hpp
        test_ssd.cpp
        test_ssd_behind.cpp
        test_ssd_limits.cpp
        test_sweep.cpp
        test_threads.cpp
)

target_link_libraries(test_prompt_cache
    PRIVATE
        ttiom_test_main
        ttiom_prompt_cache
)
# xxhash.h, for test_ssd.cpp's independent header checksum.
target_include_directories(test_prompt_cache SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xxhash)

ttiom_add_test(NAME host_prompt_cache COMMAND test_prompt_cache --test-suite-exclude=properties,ssd LABEL host)
# RetentionPolicy's properties (006-CACHE/RETENTION), 20 seeds x 2,000 operations in memory: 2.68 s and 0 B
# written (2026-11-28, load 17.3-32.9, I/O full avg60 4.3-10.8, not quiet).
ttiom_add_test(NAME host_prompt_cache_properties COMMAND test_prompt_cache --test-suite=properties LABEL host)
# The SSD Tier's files (006-CACHE/SSD-STORE) in per-case temp directories under TMPDIR: B = 8, payloads <= 64 KiB.
ttiom_add_test(NAME host_prompt_cache_ssd COMMAND test_prompt_cache --test-suite=ssd LABEL host)

# A fetch against a cancel with the interleaving forced (Review R2-1): its own executable, since it replaces
# aligned_alloc. About 0.6 s of fixed sleeps, a few KiB written under TMPDIR.
add_executable(test_prompt_cache_race ssd_support.hpp test_ssd_race.cpp)
target_link_libraries(test_prompt_cache_race PRIVATE ttiom_test_main ttiom_prompt_cache)
ttiom_add_test(NAME host_prompt_cache_ssd_race COMMAND test_prompt_cache_race LABEL host)
