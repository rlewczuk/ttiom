# SPDX-License-Identifier: Apache-2.0

# The Host Cache's tests (005-SSD-STREAMING/HOST-TIER/HOST-CACHE, HOST-FILL): a fake HostReads completes the reads by hand; the
# region is checked through /proc. No files, no device.
add_executable(test_hostcache
        host_cache_test.hpp
        test_fill.cpp
        test_reads.cpp
        test_region.cpp
        test_states.cpp
        test_tick.cpp
)

target_link_libraries(test_hostcache
    PRIVATE
        ttiom_test_main
        libttiom
)

ttiom_add_test(NAME host_hostcache COMMAND test_hostcache LABEL host)
