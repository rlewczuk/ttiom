// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

// The host planning of ttiom::ops::mxfp4_matmul (004-IQUANTS/MXFP4-MATMUL's A1). The kernels
// (kernels/{reader,compute,writer}.cpp) derive the units and items on the device with the same formulas; these are
// their host mirror, and the op's sizes.
namespace ttiom::ops::detail {

// The cap on an x block's tiles, mt · kb: two blocks (the cb_x ring) of bf16 tiles take 640 KiB of L1.
inline constexpr std::uint32_t kMxfp4XBlockTiles = 160;

// K tiles per K block for x blocks of mt tile rows: the largest divisor of kt that is a multiple of 8 with
// mt · kb <= 160, else the largest even one. Throws std::invalid_argument when there is none (kt odd or 0).
std::uint32_t mxfp4_block_k(std::uint32_t kt, std::uint32_t mt);

// A unit is one x block of mt tile rows against one slot: an active slot in ascending order (scan) or a group
// (grouped). Item g = unit · nt + c (output column c of the unit) goes to core g mod cores. The items of `unit` on
// `core` are the columns first, first + cores, ... below nt; count is 0 when first >= nt. The zero fill of scan
// mode's inactive slots splits their (q-th inactive slot, column) tiles the same way, with q for the unit.
struct Mxfp4Items {
    std::uint32_t first;
    std::uint32_t count;
};
Mxfp4Items mxfp4_items(std::uint32_t unit, std::uint32_t nt, std::uint32_t cores, std::uint32_t core);

// The most items of one unit on one core: ceil(nt / cores).
std::uint32_t mxfp4_max_items(std::uint32_t nt, std::uint32_t cores);

// The x multicast rectangle: the bounding box of the cores' virtual NoC coordinates (x, y), logical core i at
// coords[i]. Throws std::invalid_argument when two cores share coordinates or the box is not grid_y rows high.
struct Mxfp4Rect {
    std::uint32_t x0, y0, x1, y1;
};
Mxfp4Rect mxfp4_mcast_rect(std::span<const std::pair<std::uint32_t, std::uint32_t>> coords, std::uint32_t grid_y);

// The scan units from the mask's bf16 bits: slot s is active iff mask[s] & 0x7FFF != 0 (-0 inactive).
std::vector<std::uint32_t> mxfp4_scan_units(std::span<const std::uint16_t> mask);

}  // namespace ttiom::ops::detail
