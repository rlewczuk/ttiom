// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

namespace ttiom::ops::detail {

// What one core of a split_sinkhorn program does: tiles [first_tile, first_tile + tiles) of mixes, reading its
// columns [column_begin, column_end), computing pre/post (planes 0-7) and/or comb (planes 8-23), writing planes
// [plane_begin, plane_end) (plane j < 4 is pre[j], 4 + j post[j], 8 + c comb column c).
struct SinkhornCore {
    std::uint32_t first_tile, tiles;
    std::uint32_t column_begin, column_end;
    std::uint32_t plane_begin, plane_end;
    bool pre_post, comb;
};

// The work of one call on a core grid. Core i of `cores` is logical (i / grid_y, i % grid_y).
// S = cores_per_tile = 1: each core all of its tiles' columns and planes, the tiles dealt as split_work_to_cores.
// S = 1 + C >= 2: one tile a core, core S·t + 0 pre and post of tile t (columns and planes 0-7), core S·t + 1 + k
// comb planes 8 + 16k/C .. 8 + 16(k + 1)/C from columns 8-23. Each core computes what its planes need on its own
// (no exchange), so every value is the same instruction sequence on the same inputs for every S.
struct SinkhornPartition {
    std::uint32_t tiles;
    std::uint32_t cores_per_tile;
    std::vector<SinkhornCore> cores;
};

// cores_per_tile = 0: the default S, the largest of 9, 5, 3, 2 with tiles · S <= grid cores, else 1. Throws
// std::invalid_argument when tiles is 0, S is not one of 1, 2, 3, 5, 9, 17, or tiles · S > grid cores for S >= 2.
SinkhornPartition sinkhorn_partition(
    std::uint32_t tiles, std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t cores_per_tile = 0);

}  // namespace ttiom::ops::detail
