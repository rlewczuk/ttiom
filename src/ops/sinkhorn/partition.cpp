// SPDX-License-Identifier: Apache-2.0

#include "ops/sinkhorn/partition.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>

namespace ttiom::ops::detail {

SinkhornPartition sinkhorn_partition(
    std::uint32_t tiles, std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t cores_per_tile) {
    const std::uint64_t grid = std::uint64_t{grid_x} * grid_y;
    if (tiles == 0) {
        throw std::invalid_argument("split_sinkhorn: no tiles");
    }
    if (cores_per_tile == 0) {
        cores_per_tile = 1;
        for (const std::uint32_t s : {9U, 5U, 3U, 2U}) {
            if (std::uint64_t{tiles} * s <= grid) {
                cores_per_tile = s;
                break;
            }
        }
    } else if (constexpr std::uint32_t allowed[] = {1, 2, 3, 5, 9, 17};
               std::ranges::find(allowed, cores_per_tile) == std::end(allowed)) {
        throw std::invalid_argument(
            "split_sinkhorn: " + std::to_string(cores_per_tile) + " cores a tile, not 1, 2, 3, 5, 9 or 17");
    } else if (cores_per_tile > 1 && std::uint64_t{tiles} * cores_per_tile > grid) {
        throw std::invalid_argument(
            "split_sinkhorn: " + std::to_string(tiles) + " tiles at " + std::to_string(cores_per_tile) +
            " cores each, over the grid's " + std::to_string(grid));
    }
    SinkhornPartition p{.tiles = tiles, .cores_per_tile = cores_per_tile, .cores = {}};
    if (cores_per_tile == 1) {
        const auto cores = static_cast<std::uint32_t>(std::min<std::uint64_t>(grid, tiles));
        const std::uint32_t base = tiles / cores, extra = tiles % cores;
        for (std::uint32_t i = 0; i < cores; ++i) {
            p.cores.push_back(SinkhornCore{
                .first_tile = (i * base) + std::min(i, extra),
                .tiles = base + (i < extra ? 1 : 0),
                .column_begin = 0,
                .column_end = 24,
                .plane_begin = 0,
                .plane_end = 24,
                .pre_post = true,
                .comb = true});
        }
        return p;
    }
    const std::uint32_t chunks = cores_per_tile - 1;
    for (std::uint32_t t = 0; t < tiles; ++t) {
        p.cores.push_back(SinkhornCore{
            .first_tile = t,
            .tiles = 1,
            .column_begin = 0,
            .column_end = 8,
            .plane_begin = 0,
            .plane_end = 8,
            .pre_post = true,
            .comb = false});
        for (std::uint32_t k = 0; k < chunks; ++k) {
            p.cores.push_back(SinkhornCore{
                .first_tile = t,
                .tiles = 1,
                .column_begin = 8,
                .column_end = 24,
                .plane_begin = 8 + (16 * k / chunks),
                .plane_end = 8 + (16 * (k + 1) / chunks),
                .pre_post = false,
                .comb = true});
        }
    }
    return p;
}

}  // namespace ttiom::ops::detail
