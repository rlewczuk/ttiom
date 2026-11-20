// SPDX-License-Identifier: Apache-2.0

#include "ops/hc_mixes/partition.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ttiom::ops::detail {

namespace {

constexpr std::size_t kFp32Tile = 4096;
constexpr std::size_t kBf16Tile = 2048;

}  // namespace

std::size_t hc_mixes_l1_bytes(std::uint32_t chunks) {
    const std::size_t kc = kHcMixesKTiles / chunks;
    return (2 * kc * kFp32Tile)                     // x
           + (2 * (2 * kc * kBf16Tile))             // fn_hi, fn_lo
           + (2 * kc * kBf16Tile)                   // x_hi, x_lo
           + (2 * (2 * kFp32Tile))                  // the partials
           + (2 * std::size_t{chunks} * kFp32Tile)  // the reducer's slots
           + kFp32Tile;                             // the output tile
}

HcMixesPartition hc_mixes_partition(
    std::uint32_t rows, std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t chunks) {
    const std::uint32_t grid = grid_x * grid_y;
    if (rows == 0 || rows % 32 != 0) {
        throw std::invalid_argument("hc_mixes: R = " + std::to_string(rows) + " is not a positive multiple of 32");
    }
    const std::uint32_t row_tiles = rows / 32;
    if (chunks == 0) {
        for (std::uint32_t c = std::min(grid, kHcMixesKTiles); c >= 1; --c) {
            if (kHcMixesKTiles % c == 0 && kHcMixesKTiles / c >= kHcMixesMinChunkTiles &&
                hc_mixes_l1_bytes(c) <= kHcMixesL1Budget) {
                chunks = c;
                break;
            }
        }
        if (chunks == 0) {
            throw std::invalid_argument(
                "hc_mixes: no chunk count fits " + std::to_string(kHcMixesL1Budget) + " bytes of L1 on a grid of " +
                std::to_string(grid) + " cores");
        }
    } else if (kHcMixesKTiles % chunks != 0 || chunks > grid) {
        throw std::invalid_argument(
            "hc_mixes: " + std::to_string(chunks) + " chunks do not divide 640 K tiles over " + std::to_string(grid) +
            " cores");
    }
    if (hc_mixes_l1_bytes(chunks) > kHcMixesL1Budget) {
        throw std::invalid_argument(
            "hc_mixes: " + std::to_string(chunks) + " chunks need " + std::to_string(hc_mixes_l1_bytes(chunks)) +
            " bytes of L1 per core, over " + std::to_string(kHcMixesL1Budget));
    }

    HcMixesPartition p{
        .chunks = chunks,
        .chunk_tiles = kHcMixesKTiles / chunks,
        .row_tiles = row_tiles,
        .launches = {},
        .l1_bytes = hc_mixes_l1_bytes(chunks)};
    for (std::uint32_t t0 = 0; t0 < row_tiles; t0 += grid) {
        HcMixesLaunch& l = p.launches.emplace_back(HcMixesLaunch{
            .row_tile0 = t0,
            .row_tiles = std::min(grid, row_tiles - t0),
            .cores = 0,
            .split = false,
            .first = {},
            .count = {}});
        const std::uint32_t units = l.row_tiles * chunks;
        l.cores = std::min(grid, units);
        l.split = 2 * l.row_tiles <= l.cores;
        const std::uint32_t base = units / l.cores;
        const std::uint32_t extra = units % l.cores;
        for (std::uint32_t i = 0; i < l.cores; ++i) {
            l.first.push_back((i * base) + std::min(i, extra));
            l.count.push_back(base + (i < extra ? 1 : 0));
        }
    }
    return p;
}

std::uint32_t hc_mixes_square_reducer(const HcMixesLaunch& l, std::uint32_t tile) {
    return l.split ? l.row_tiles + tile : tile;
}

HcMixesRole hc_mixes_role(const HcMixesLaunch& l, std::uint32_t chunks, std::uint32_t core) {
    const std::uint32_t c = chunks;
    if (!l.split) {
        return core < l.row_tiles ? HcMixesRole{kHcMixesProjection | kHcMixesSquares, core, 2 * c}
                                  : HcMixesRole{0, 0, 0};
    }
    if (core < l.row_tiles) {
        return {kHcMixesProjection, core, c};
    }
    if (core < 2 * l.row_tiles) {
        return {kHcMixesSquares, core - l.row_tiles, c};
    }
    return {0, 0, 0};
}

}  // namespace ttiom::ops::detail
