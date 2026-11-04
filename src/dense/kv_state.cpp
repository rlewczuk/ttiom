// SPDX-License-Identifier: Apache-2.0

#include "dense/kv_state.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

namespace ttiom::dense {

namespace {

constexpr std::uint32_t kStateSlots = 2;  // the ratio-2 compressor's group

// ROW_MAJOR zeros are filled on the host and written whole, so the device rows read zero.
ttnn::Tensor zeros(ttnn::MeshDevice& device, std::int64_t rows, int width, ttnn::DataType dtype) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(width)}),
        dtype,
        ttnn::Layout::ROW_MAJOR,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

}  // namespace

KvState allocate_kv_state(ttnn::MeshDevice& device, const LayerTable& table, tt::tt_metal::DataType kv_dtype) {
    const ModelArgs& args = table.args();
    KvState state;
    for (const KvGroup& g : table.groups()) {
        state.kv_group.push_back(zeros(device, g.rows, args.head_dim, kv_dtype));
        if (g.source < 0) {
            continue;
        }
        state.index_keys.emplace(g.source, zeros(device, g.compressed_rows, args.index_head_dim, kv_dtype));
        if (g.ratio == 2) {
            state.compressor_state.emplace(
                g.source, zeros(device, kStateSlots, 2 * args.head_dim, ttnn::DataType::FLOAT32));
        }
    }
    reset_compressor_state(state);
    return state;
}

void reset_compressor_state(KvState& state) {
    for (auto& [layer, t] : state.compressor_state) {
        const std::uint32_t width = t.logical_shape()[-1];  // kv ‖ score
        std::vector<float> reset(static_cast<std::size_t>(kStateSlots) * width, 0.0f);
        for (std::uint32_t slot = 0; slot < kStateSlots; ++slot) {
            std::fill_n(&reset[slot * width + width / 2], width / 2, -std::numeric_limits<float>::infinity());
        }
        ttnn::copy_to_device(t.device()->mesh_command_queue(0), reinterpret_cast<const std::byte*>(reset.data()), t);
    }
}

}  // namespace ttiom::dense
