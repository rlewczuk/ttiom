// SPDX-License-Identifier: Apache-2.0

#include "ops/index_list/partition.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ttiom::ops::detail {

IndexListPartition index_list_partition(
    std::uint32_t rows, std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t chunks) {
    const std::uint32_t grid = grid_x * grid_y;
    if (rows == 0) {
        throw std::invalid_argument("index_list: R = 0");
    }
    if (chunks == 0) {
        chunks = 1;
        for (std::uint32_t c = kIndexListMaxChunks; c > 1; --c) {
            if (std::uint64_t{rows} * c <= grid) {
                chunks = c;
                break;
            }
        }
    } else if (chunks > kIndexListGranules) {
        throw std::invalid_argument(
            "index_list: " + std::to_string(chunks) + " chunks, over the row's " + std::to_string(kIndexListGranules) +
            " granules");
    }
    IndexListPartition p{.rows = rows, .chunks = chunks, .bounds = {0}, .cores = 0, .first = {}, .count = {}};
    for (std::uint32_t c = 0, g = 0; c < chunks; ++c) {
        g += (kIndexListGranules / chunks) + (c < kIndexListGranules % chunks ? 1 : 0);
        p.bounds.push_back(g);
    }
    const std::uint64_t units = std::uint64_t{rows} * chunks;
    p.cores = static_cast<std::uint32_t>(std::min<std::uint64_t>(grid, units));
    const auto base = static_cast<std::uint32_t>(units / p.cores);
    const auto extra = static_cast<std::uint32_t>(units % p.cores);
    for (std::uint32_t i = 0; i < p.cores; ++i) {
        p.first.push_back((i * base) + std::min(i, extra));
        p.count.push_back(base + (i < extra ? 1 : 0));
    }
    return p;
}

}  // namespace ttiom::ops::detail
