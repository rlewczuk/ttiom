// SPDX-License-Identifier: Apache-2.0

#include "dense/buffers.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>

#include "dense/hc.hpp"

namespace ttiom::dense {

namespace {

// tt-metal does not clear DRAM, and the first steps read rows no write touched (docs/architecture.md § 3.7).
ttnn::Tensor zeros(ttnn::MeshDevice& device, int R, int width, ttnn::DataType dtype, ttnn::Layout layout) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(width)}),
        dtype,
        layout,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

}  // namespace

Buffers::Buffers(ttnn::MeshDevice& device, int R, int W, KvState& state) :
    kv(state),
    embed_rows(zeros(device, R, W, ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR)),
    streams(zeros(device, R, kStreams * W, ttnn::DataType::FLOAT32, ttnn::Layout::TILE)),
    streams_mid(zeros(device, R, kStreams * W, ttnn::DataType::FLOAT32, ttnn::Layout::TILE)),
    attn_in(zeros(device, R, W, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE)),
    attn_out(zeros(device, R, W, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE)),
    x(zeros(device, R, W, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE)),
    x_fp8(zeros(device, R, W, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE)),
    staging(zeros(device, R, staging_width(W), ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR)),
    staging_x(hc::page_view(
        staging,
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(2 * staging_width(W))}),
        0,
        ttnn::Layout::ROW_MAJOR,
        ttnn::DataType::BFLOAT16)),
    moe_out(zeros(device, R, W, ttnn::DataType::FLOAT32, ttnn::Layout::TILE)),
    ffn_out(zeros(device, R, W, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE)),
    R_(R) {}

void Buffers::add(std::string name, ttnn::Tensor t) {
    const std::string key = name;
    if (!shared_.emplace(std::move(name), std::move(t)).second) {
        throw std::invalid_argument("buffers: " + key + " is taken");
    }
}

ttnn::Tensor& Buffers::get(std::string_view name) {
    const auto it = shared_.find(name);
    if (it == shared_.end()) {
        throw std::out_of_range("buffers: no tensor " + std::string(name));
    }
    return it->second;
}

}  // namespace ttiom::dense
