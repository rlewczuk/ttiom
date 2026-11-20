# SPDX-License-Identifier: Apache-2.0

# The Expert Cache and its Promotion pipeline (002-ENGINE/CACHE), part of libttiom. It uses
# only the header types of ttiom_placement.
target_sources(libttiom
    PRIVATE
        device_slot_writer.cpp
        device_slot_writer.hpp
        expert_cache.cpp
        expert_table.cpp
        expert_table.hpp
        pipeline.cpp
        pipeline.hpp
        reader_expert_reader.cpp
        residency.cpp
        residency.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/cache/expert_cache.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/cache/slot_writer.hpp
)
