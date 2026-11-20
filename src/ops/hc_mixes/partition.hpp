// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ttiom::ops::detail {

inline constexpr std::uint32_t kHcMixesK = 20480;                // the streams' width, 4 · 5120
inline constexpr std::uint32_t kHcMixesKTiles = kHcMixesK / 32;  // 640
// The default C keeps at least this many K tiles per chunk: a worker takes ~1.35 us per K tile, each reducer ~0.24 us
// per slot it adds, so at R = 32 on the p150a C = 20 / 32 / 40 / 80 took 53.7 / 41.0 / 39.6 / 43.5 us per call
// (opbench, split reducers).
inline constexpr std::uint32_t kHcMixesMinChunkTiles = 16;
inline constexpr std::size_t kHcMixesL1Budget = std::size_t{1024} * 1024;  // CB bytes per core

// The work of one hc_mixes call on a core grid. R's T = R / 32 row tiles run in launches (programs, in order on one
// CQ) of at most `grid` row tiles each, all full but the last. A unit of a launch is (row tile t, chunk c), t local to
// the launch: K tiles [c·Kc, (c + 1)·Kc) of row tile row_tile0 + t, unit index u = t·C + c. Core i (logical
// (i / grid_y, i % grid_y), i < cores) runs units [first[i], first[i] + count[i]) in that order.
//
// The order (Reproducible Mode): a unit sums its K tiles in ascending k, in one fp32 Dest tile, and sends its two fp32
// partials, the projection to slot c of local row tile t's projection reducer (core t) and Σ x² per element to slot
// C + c of its square reducer. The square reducer adds slots C, C + 1, …, 2C − 1 in that order whatever their arrival
// order, row-reduces them and forms the scale column; the projection reducer adds slots 0, 1, …, C − 1 in that order
// and multiplies by the scale. When the launch's grid has room (split: 2·row_tiles <= cores) the square reducer is core
// row_tiles + t and sends the scale, packed fp32 (an identity), to slot C of core t; otherwise core t does both. Either
// way every element sees the same fp32 operations in the same order, so every row's result depends on C alone, never
// on the launch, the deal, R or the placement, and C depends on the grid alone; the deal and the placement depend on
// (the launch's row tiles, grid) alone.
struct HcMixesLaunch {
    std::uint32_t row_tile0;  // its first row tile
    std::uint32_t row_tiles;  // <= grid cores; local row tile t's projection reducer is core t
    std::uint32_t cores;      // min(grid cores, row_tiles · C)
    bool split;               // 2·row_tiles <= cores: local row tile t's square reducer is core row_tiles + t
    std::vector<std::uint32_t> first, count;
};

struct HcMixesPartition {
    std::uint32_t chunks;                 // C, a divisor of 640
    std::uint32_t chunk_tiles;            // Kc = 640 / C
    std::uint32_t row_tiles;              // T = R / 32
    std::vector<HcMixesLaunch> launches;  // one for T <= grid cores
    std::size_t l1_bytes;                 // CB bytes per core, hc_mixes_l1_bytes(C)
};

// A core's reducer role: bits of these, 0 on a core that only runs units.
inline constexpr std::uint32_t kHcMixesProjection = 1;
inline constexpr std::uint32_t kHcMixesSquares = 2;

struct HcMixesRole {
    std::uint32_t role;  // kHcMixesProjection | kHcMixesSquares bits
    std::uint32_t tile;  // the row tile it reduces (0 when role is 0)
    // Increments it waits for on the partials' semaphore, one per partial it receives: C, or 2C on a flat reducer. A
    // split projection reducer then waits for the scale on a semaphore of its own, so that it adds its C slots while
    // the square reducer adds the other C.
    std::uint32_t waits;
};

// Local row tile t's square reducer core in launch l.
std::uint32_t hc_mixes_square_reducer(const HcMixesLaunch& l, std::uint32_t tile);
// Core i's role in launch l of a partition of C chunks, i < l.cores; its tile is local to the launch.
HcMixesRole hc_mixes_role(const HcMixesLaunch& l, std::uint32_t chunks, std::uint32_t core);

// CB bytes per core at C chunks: x, fn_hi and fn_lo double-buffered by chunk, x's halves, two partials
// double-buffered, the 2C receive slots and the output tile.
std::size_t hc_mixes_l1_bytes(std::uint32_t chunks);

// chunks = 0: the default C, the largest divisor of 640 with C <= grid cores, Kc >= kHcMixesMinChunkTiles and
// hc_mixes_l1_bytes(C) <= kHcMixesL1Budget. Throws std::invalid_argument when rows is not a positive multiple of 32,
// an override does not divide 640 or exceeds the grid's cores, or the CBs exceed the budget.
HcMixesPartition hc_mixes_partition(
    std::uint32_t rows, std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t chunks = 0);

}  // namespace ttiom::ops::detail
