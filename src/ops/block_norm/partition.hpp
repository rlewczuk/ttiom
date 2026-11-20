// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ttiom::ops::detail {

// The fallback default C, for a width or grid kBlockNormChunksByWidth does not cover, keeps at least this many W tiles
// per chunk. A call takes ~14 us fixed + ~0.8 us per tile of a unit + ~0.27 us per reducer slot: at R = 32, W = 5120 on
// the p150a C = 10 / 16 / 20 / 32 / 40 took 32.9 / 25.0 / 26.3 / 24.3 / 28.4 us per call (opbench).
inline constexpr std::uint32_t kBlockNormMinChunkTiles = 5;

// The default C tuned per width (opbench block_norm/*, p150a, R = 32, us per call): W = 128 C = 1 / 2 / 4: 11.6 / 8.9 /
// 7.6; W = 512 C = 2 / 4 / 8 / 16: 17.5 / 13.5 / 11.4 / 12.4; W = 1280 C = 5 / 8 / 10 / 20: 19.3 / 15.0 / 16.9 / 16.0;
// W = 5120 as above. An entry applies when its C fits the grid and the L1 budget, else the fallback rule.
struct BlockNormChunks {
    std::uint32_t width_tiles;
    std::uint32_t chunks;
};
inline constexpr BlockNormChunks kBlockNormChunksByWidth[] = {{4, 4}, {16, 8}, {40, 8}, {160, 32}};
inline constexpr std::size_t kBlockNormL1Budget = std::size_t{1024} * 1024;  // CB bytes per core

// The work of one block_norm call on a core grid. Wt = W / 32; R's T = R / 32 row tiles run in launches (programs, in
// order on one CQ) of at most `grid` row tiles each, all full but the last. A unit of a launch is (row tile t, chunk
// c), t local to the launch: W tiles [c·Kc, (c + 1)·Kc) of row tile row_tile0 + t, unit index u = t·C + c. Core i
// (logical (i / grid_y, i % grid_y), i < cores) runs units [first[i], first[i] + count[i]) in that order; local row
// tile t's reducer is core t.
//
// The order (Reproducible Mode): a unit adds x² of its tiles in ascending k in one fp32 Dest tile, row-reduces it and
// sends the column to slot c of its reducer, which adds slots c = 0, 1, …, C − 1 in that order whatever their arrival
// order. So every row's statistic depends on (W, C) alone, never on the launch, the deal or R, and C on (W, grid)
// alone.
struct BlockNormLaunch {
    std::uint32_t row_tile0;  // its first row tile
    std::uint32_t row_tiles;  // <= grid cores
    std::uint32_t cores;      // min(grid cores, row_tiles · C)
    std::vector<std::uint32_t> first, count;
};

struct BlockNormPartition {
    std::uint32_t width_tiles;              // Wt
    std::uint32_t chunks;                   // C, a divisor of Wt
    std::uint32_t chunk_tiles;              // Kc = Wt / C
    std::uint32_t row_tiles;                // T = R / 32
    std::vector<BlockNormLaunch> launches;  // one for T <= grid cores
    std::size_t l1_bytes;                   // CB bytes per core, block_norm_l1_bytes(Wt, C)
};

// x tiles per read barrier, weight tiles per group and out tiles per write group: a divisor of Kc up to 4.
std::uint32_t block_norm_group(std::uint32_t chunk_tiles);

// CB bytes per core at Wt W tiles and C chunks: a unit's Kc x tiles, the weight's raw and widened tiles and the out
// tiles by group, the partials, C receive slots, the scale, and C scale slots (the most units a core gets in a launch:
// its row tiles <= its cores).
std::size_t block_norm_l1_bytes(std::uint32_t width_tiles, std::uint32_t chunks);

// chunks = 0: the default C, Wt's entry in kBlockNormChunksByWidth when it fits, else the largest divisor of Wt with
// C <= grid cores, Kc >= kBlockNormMinChunkTiles and the CBs within kBlockNormL1Budget, else 1. Throws
// std::invalid_argument when rows or width is not a positive multiple of 32, an override does not divide Wt or exceeds
// the grid's cores, or the CBs exceed the budget.
BlockNormPartition block_norm_partition(
    std::uint32_t rows, std::uint32_t width, std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t chunks = 0);

}  // namespace ttiom::ops::detail
