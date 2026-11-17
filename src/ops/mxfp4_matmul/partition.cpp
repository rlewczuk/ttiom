// SPDX-License-Identifier: Apache-2.0

#include "ops/mxfp4_matmul/partition.hpp"

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace ttiom::ops::detail {

std::uint32_t mxfp4_block_k(std::uint32_t kt, std::uint32_t mt) {
    if (kt == 0 || kt % 2 != 0 || mt == 0) {
        throw std::invalid_argument(
            "mxfp4_matmul: no K block for " + std::to_string(kt) + " K tiles, " + std::to_string(mt) + " x tile rows");
    }
    std::uint32_t even = 0;
    for (std::uint32_t kb = kt; kb >= 2; kb -= 2) {
        if (kt % kb != 0 || mt * kb > kMxfp4XBlockTiles) {
            continue;
        }
        if (kb % 8 == 0) {
            return kb;
        }
        even = std::max(even, kb);
    }
    if (even == 0) {
        throw std::invalid_argument(
            "mxfp4_matmul: no K block for " + std::to_string(kt) + " K tiles, " + std::to_string(mt) + " x tile rows");
    }
    return even;
}

Mxfp4Items mxfp4_items(std::uint32_t unit, std::uint32_t nt, std::uint32_t cores, std::uint32_t core) {
    const std::uint32_t first = (core + cores - ((unit * nt) % cores)) % cores;
    return {first, first < nt ? ((nt - 1 - first) / cores) + 1 : 0};
}

std::uint32_t mxfp4_max_items(std::uint32_t nt, std::uint32_t cores) { return (nt + cores - 1) / cores; }

Mxfp4Rect mxfp4_mcast_rect(std::span<const std::pair<std::uint32_t, std::uint32_t>> coords, std::uint32_t grid_y) {
    if (coords.empty()) {
        throw std::invalid_argument("mxfp4_matmul: no cores");
    }
    Mxfp4Rect r{std::numeric_limits<std::uint32_t>::max(), std::numeric_limits<std::uint32_t>::max(), 0, 0};
    const std::set<std::pair<std::uint32_t, std::uint32_t>> seen(coords.begin(), coords.end());
    for (const auto& [x, y] : coords) {
        r.x0 = std::min(r.x0, x);
        r.y0 = std::min(r.y0, y);
        r.x1 = std::max(r.x1, x);
        r.y1 = std::max(r.y1, y);
    }
    // Blackhole's worker columns skip virtual x 8 and 9 (not Tensix); a multicast over the bounding rectangle
    // reaches the Tensix cores in it, as tt-metal's own multicasts over logical core ranges do.
    if (seen.size() != coords.size() || r.y1 - r.y0 + 1 != grid_y) {
        throw std::invalid_argument("mxfp4_matmul: unexpected worker core coordinates");
    }
    return r;
}

std::vector<std::uint32_t> mxfp4_scan_units(std::span<const std::uint16_t> mask) {
    std::vector<std::uint32_t> units;
    for (std::uint32_t s = 0; s < mask.size(); ++s) {
        if ((mask[s] & 0x7FFFU) != 0) {
            units.push_back(s);
        }
    }
    return units;
}

}  // namespace ttiom::ops::detail
