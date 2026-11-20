# SPDX-License-Identifier: Apache-2.0

# The Host Cache (005-SSD-STREAMING/HOST-TIER/HOST-CACHE), part of libttiom: the slot region, map and states over
# the reader.
target_sources(libttiom
    PRIVATE
        host_cache.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/hostcache/host_cache.hpp
)
