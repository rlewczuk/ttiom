// SPDX-License-Identifier: Apache-2.0

#include "dense/kv_state.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/memory_report.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::dense {

namespace {

constexpr std::uint32_t kSlotsPerSession = 2;   // the ratio-2 compressor's group
constexpr std::uint32_t kStateWidth = 1'024;    // kv ‖ score, 2 · head_dim
constexpr std::int64_t kPartnerRows = 32;       // one decode tile of rows (§ 8.2.3)
constexpr std::int64_t kTileBytesPerRow = 136;  // a bfp8_b tile of 32 × 32 is 1,088 B: 34 B a row per 32 values

// ROW_MAJOR zeros are filled on the host and written whole, so the device rows read zero.
ttnn::Tensor zeros(ttnn::MeshDevice& device, std::int64_t rows, int width, ttnn::DataType dtype) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(width)}),
        dtype,
        ttnn::Layout::ROW_MAJOR,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

// bfp8_b TILE zeros from a host buffer of zero bytes (an all-zero bfp8_b block is 0.0): ttnn::zeros would fill them
// with a device program, whose binary would land in the measured bytes.
ttnn::Tensor tile_zeros(ttnn::MeshDevice& device, std::int64_t rows, int width) {
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(width)}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT8_B, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    ttnn::Tensor t = ttnn::create_device_tensor(spec, &device);
    const std::vector<std::byte> host(spec.compute_packed_buffer_size_bytes(), std::byte{0});
    ttnn::copy_to_device(device.mesh_command_queue(0), host.data(), t);
    tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));  // host dies at return
    return t;
}

ttnn::Tensor u32_table(ttnn::MeshDevice& device, std::vector<std::uint32_t> values) {
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({static_cast<std::uint32_t>(values.size())}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(std::move(values), spec, &device);
}

// kv 0, score -inf in `slots` slots.
std::vector<float> reset_slots(std::uint32_t slots) {
    std::vector<float> v(static_cast<std::size_t>(slots) * kStateWidth, 0.0f);
    for (std::uint32_t slot = 0; slot < slots; ++slot) {
        std::fill_n(
            &v[(slot * kStateWidth) + (kStateWidth / 2)], kStateWidth / 2, -std::numeric_limits<float>::infinity());
    }
    return v;
}

}  // namespace

KvState allocate_kv_state(
    ttnn::MeshDevice& device, const LayerTable& table, tt::tt_metal::DataType kv_dtype, std::size_t* tile_bytes) {
    const ModelArgs& args = table.args();
    KvState state;
    for (const KvGroup& g : table.groups()) {
        state.kv_group.push_back(zeros(device, g.rows, args.head_dim, kv_dtype));
        if (g.source < 0) {
            continue;
        }
        state.index_keys.emplace(
            g.source, zeros(device, table.index_key_rows(g.source), args.index_head_dim, kv_dtype));
        if (g.ratio == 2) {
            state.compressor_state.emplace(
                g.source, zeros(device, table.state_slots(), 2 * args.head_dim, ttnn::DataType::FLOAT32));
        }
    }
    if (table.sessions() > 1) {
        state.partner = zeros(device, kPartnerRows, 2 * args.head_dim, ttnn::DataType::FLOAT32);
        state.ring_scratch = zeros(device, kSessionRing, args.head_dim, kv_dtype);
        std::vector<std::uint32_t> all(kSessionRing);
        std::iota(all.begin(), all.end(), 0u);
        state.all160 = u32_table(device, std::move(all));
        state.in160 = u32_table(device, std::vector<std::uint32_t>(kSessionRing, ops::skip_row));
        state.back160 = u32_table(device, std::vector<std::uint32_t>(kSessionRing, ops::skip_row));
        state.out_rows = u32_table(device, std::vector<std::uint32_t>(table.ring_slots(), ops::skip_row));
    }
    const std::size_t before = allocated_bytes(device);
    for (const KvGroup& g : table.groups()) {
        if (g.source >= 0) {
            state.index_key_tiles.emplace(
                g.source, tile_zeros(device, table.tile_copy_rows(g.source), args.index_head_dim));
        }
    }
    if (tile_bytes != nullptr) {
        *tile_bytes = allocated_bytes(device) - before;
    }
    reset_compressor_state(state);
    return state;
}

void reset_compressor_state(KvState& state) {
    for (auto& [layer, t] : state.compressor_state) {
        const std::vector<float> reset = reset_slots(t.logical_shape()[-2]);
        ttnn::copy_to_device(t.device()->mesh_command_queue(0), reinterpret_cast<const std::byte*>(reset.data()), t);
    }
}

void reset_session_state(KvState& state, int s) {
    // A region write does not block: the source outlives it.
    static const std::vector<float> reset = reset_slots(kSlotsPerSession);
    const std::size_t bytes = reset.size() * sizeof(float);
    for (auto& [layer, t] : state.compressor_state) {
        ttnn::copy_to_device(
            t.device()->mesh_command_queue(0),
            reinterpret_cast<const std::byte*>(reset.data()),
            t,
            tt::tt_metal::BufferRegion(static_cast<std::size_t>(s) * bytes, bytes));
    }
}

std::size_t kv_session_bytes(const LayerTable& table) {
    const ModelArgs& args = table.args();
    const auto kv_row = static_cast<std::int64_t>(args.head_dim) * 2;  // bf16
    const auto key_row = static_cast<std::int64_t>(args.index_head_dim) * 2;
    std::int64_t bytes = std::int64_t{table.num_layers()} * table.session_ring_slots() * kv_row;
    for (const KvGroup& g : table.groups()) {
        if (g.source < 0) {
            continue;
        }
        bytes += g.stride * (kv_row + key_row + kTileBytesPerRow);
        if (g.ratio == 2) {
            bytes += std::int64_t{kSlotsPerSession} * kStateWidth * static_cast<std::int64_t>(sizeof(float));
        }
    }
    return static_cast<std::size_t>(bytes);
}

}  // namespace ttiom::dense
