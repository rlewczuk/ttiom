// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

namespace ttiom::ops::detail {

// A list row's 640 entries as 40 granules of 16 u32 (64 B, the largest NoC alignment), so that every chunk's
// DRAM and L1 offsets stay aligned.
inline constexpr std::uint32_t kIndexListGranule = 16;
inline constexpr std::uint32_t kIndexListGranules = 640 / kIndexListGranule;
// The default C's cap: more chunks only multiply the per-unit reads of the slots and picks rows.
inline constexpr std::uint32_t kIndexListMaxChunks = 4;

// The work of one index_list call on a core grid. A unit is (row r, chunk c), u = r·C + c: list columns
// [16·bounds[c], 16·bounds[c + 1]). Core i (logical (i / grid_y, i % grid_y), i < cores) runs units
// [first[i], first[i] + count[i]) in that order.
struct IndexListPartition {
    std::uint32_t rows;                 // R
    std::uint32_t chunks;               // C
    std::vector<std::uint32_t> bounds;  // C + 1 granule bounds, 0 .. 40, the larger chunks first
    std::uint32_t cores;                // min(grid cores, R·C)
    std::vector<std::uint32_t> first, count;
};

// chunks = 0: the default C, the largest C <= kIndexListMaxChunks with R·C <= grid cores, else 1. Throws
// std::invalid_argument when R is 0 or an override is outside 1 .. 40.
IndexListPartition index_list_partition(
    std::uint32_t rows, std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t chunks = 0);

}  // namespace ttiom::ops::detail
