// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "dense/eager_mode.hpp"
#include "dense/layer_table.hpp"
#include "dense/stages/stage.hpp"
#include "dense/step_tables.hpp"

// A layer's attention index list (ATTN spec § Index lists): the rows of its KV Group's tensor that each step row
// attends to, valid entries first, then kSentinel. A row's source is window_slots + ring_base | compressed +
// compressed_base | kSentinel, [kSourceWidth]; the step tables' index_perm gathers the list from it, which compacts
// the valid window and compressed entries ahead of the sentinels.
namespace ttiom::dense::attn {

// The perm a layer's list takes: its ratio's, or ratio 0's (window only) while it has no compressed part.
int perm_ratio(const LayerTable&, int layer, bool has_compressed);

// The host model of build_index_list, [R, kListWidth]: the same source and gather. compressed: [R, 512] rows
// relative to the KV Group's compressed_base, each row's first min(512, visible) valid; empty for none.
std::vector<std::uint32_t> host_index_list(
    const HostStepTables&, const LayerTable&, int layer, std::span<const std::uint32_t> compressed);

// The source row on the device: kSourceWidth padded with sentinel columns to a whole number of 32 u32, so its
// row-major pages stay aligned; the perms never select past column kListWidth.
inline constexpr int kSourcePadded = 672;

// The shape's scratch of build_index_list, in env.buffers: "attn.list.source" [1,1,R,672] u32 ROW_MAJOR,
// sentinel-filled.
void add_index_list_buffers(StageEnv&);

// Device, on CQ0: the layer's list into `list` [1,1,R,kListWidth] u32 ROW_MAJOR. compressed: [1,1,R,512] u32
// ROW_MAJOR as above, or nullptr (ratio-0 layers, and compressed layers until COMPRESS adds the compressed part).
void build_index_list(StageEnv&, int layer, const ttnn::Tensor* compressed, ttnn::Tensor& list);

// attn.topk's device list <-> golden form (TESTKIT's AttnTopk layout: 128 window positions, then 512 compressed
// rows, -1 padded). start_pos: the step's first position, for the positions of the ring slots.
PointMap topk_point_map(const LayerTable&, int layer, std::function<std::int64_t()> start_pos);
PointMap topk_point_map(const StageEnv&, int layer);  // start_pos from env.tables

}  // namespace ttiom::dense::attn
