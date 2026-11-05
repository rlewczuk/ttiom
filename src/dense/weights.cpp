// SPDX-License-Identifier: Apache-2.0

#include "dense/weights.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <stdexcept>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "ttiom/loader/io.hpp"

namespace ttiom::dense {

namespace {

constexpr std::uint64_t kPieceBytes = std::uint64_t{64} << 20;

}  // namespace

ttnn::Tensor upload_pack_tensor(ttnn::MeshDevice& device, const DevicePack& pack, const PackTensor& t) {
    if (t.layout.row_major() || t.shape.size() != 3) {
        throw std::invalid_argument("upload: " + t.name + " is not a tiled [B, R, C] tensor");
    }
    const ttnn::Shape shape =
        t.shape[0] == 1 ? ttnn::Shape({t.shape[1], t.shape[2]}) : ttnn::Shape({t.shape[0], t.shape[1], t.shape[2]});
    const tt::tt_metal::TensorSpec spec(
        shape,
        tt::tt_metal::TensorLayout(
            to_data_type(t.format), tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    if (spec.compute_packed_buffer_size_bytes() != t.bytes.size) {
        throw std::invalid_argument(
            "upload: " + t.name + ": the device buffer of " + std::to_string(spec.compute_packed_buffer_size_bytes()) +
            " B differs from the payload of " + std::to_string(t.bytes.size) + " B");
    }
    ttnn::Tensor tensor = ttnn::create_device_tensor(spec, &device);
    // Whole pages per piece, so no region splits a tile. A write may keep reading the host buffer after it
    // returns (the pinned path), so the queue finishes before the buffer is refilled.
    const std::uint64_t page = spec.compute_page_size_bytes();
    const std::uint64_t piece = std::max<std::uint64_t>(1, kPieceBytes / page) * page;
    auto& queue = device.mesh_command_queue(0);
    io::AlignedBuffer buf;
    for (std::uint64_t done = 0; done < t.bytes.size; done += piece) {
        const std::uint64_t n = std::min(piece, t.bytes.size - done);
        const auto bytes = pack.read({.file = t.bytes.file, .offset = t.bytes.offset + done, .size = n}, buf);
        ttnn::copy_to_device(queue, bytes.data(), tensor, tt::tt_metal::BufferRegion(done, n));
        tt::tt_metal::distributed::Finish(queue);
    }
    return tensor;
}

std::optional<int> Weights::uploaded_layer(std::string_view name) {
    if (name == "head.weight" || name == "norm.weight") {
        return -1;
    }
    constexpr std::string_view prefix = "layers.";
    if (!name.starts_with(prefix)) {
        return std::nullopt;
    }
    int layer = -1;
    const char* first = name.data() + prefix.size();
    const auto [end, ec] = std::from_chars(first, name.data() + name.size(), layer);
    if (ec != std::errc{} || end == first || *end != '.') {
        return std::nullopt;
    }
    const std::string_view rest(end + 1, name.data() + name.size() - (end + 1));
    if (rest.starts_with("ffn.experts.") || rest.starts_with("engram.")) {
        return std::nullopt;
    }
    return layer;
}

Weights::Weights(
    ttnn::MeshDevice& device, const DevicePack& pack, const std::optional<std::vector<int>>& layers, bool top) {
    for (const PackTensor& t : pack.tensors()) {
        const std::optional<int> layer = uploaded_layer(t.name);
        if (layer && *layer >= 0) {
            ++layer_counts_[*layer].first;
        }
        if (!layer || (*layer < 0 && !top) ||
            (*layer >= 0 && layers && std::find(layers->begin(), layers->end(), *layer) == layers->end())) {
            continue;
        }
        tensors_.emplace(t.name, upload_pack_tensor(device, pack, t));
        if (*layer >= 0) {
            ++layer_counts_[*layer].second;
        }
    }
}

bool Weights::has_layer(int layer) const {
    const auto it = layer_counts_.find(layer);
    return it != layer_counts_.end() && it->second.first > 0 && it->second.second == it->second.first;
}

bool Weights::has_top() const { return tensors_.contains("head.weight") && tensors_.contains("norm.weight"); }

const ttnn::Tensor& Weights::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::out_of_range("weights: no tensor " + name);
    }
    return it->second;
}

const ttnn::Tensor& Weights::at(int layer, std::string_view name) const {
    return find("layers." + std::to_string(layer) + "." + std::string(name));
}

const ttnn::Tensor& Weights::top(std::string_view name) const { return find(std::string(name)); }

}  // namespace ttiom::dense
