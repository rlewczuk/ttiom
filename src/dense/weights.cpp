// SPDX-License-Identifier: Apache-2.0

#include "dense/weights.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <stdexcept>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/hc.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::dense {

namespace {

constexpr std::uint64_t kPieceBytes = std::uint64_t{64} << 20;

ttnn::Shape logical_shape(const PackTensor& t) {
    return t.shape[0] == 1 ? ttnn::Shape({t.shape[1], t.shape[2]}) : ttnn::Shape({t.shape[0], t.shape[1], t.shape[2]});
}

tt::tt_metal::TensorSpec tile_spec(const ttnn::Shape& shape, ttnn::DataType dtype) {
    return tt::tt_metal::TensorSpec(
        shape,
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
}

bool split_on_upload(std::string_view name) { return name.ends_with(".hc_attn_fn") || name.ends_with(".hc_ffn_fn"); }

tt::tt_metal::TensorSpec upload_spec(const PackTensor& t) {
    if (t.layout.row_major() || t.shape.size() != 3) {
        throw std::invalid_argument("upload: " + t.name + " is not a tiled [B, R, C] tensor");
    }
    const tt::tt_metal::TensorSpec spec = tile_spec(logical_shape(t), to_data_type(t.format));
    if (spec.compute_packed_buffer_size_bytes() != t.bytes.size) {
        throw std::invalid_argument(
            "upload: " + t.name + ": the device buffer of " + std::to_string(spec.compute_packed_buffer_size_bytes()) +
            " B differs from the payload of " + std::to_string(t.bytes.size) + " B");
    }
    return spec;
}

struct Piece {
    std::size_t tensor;
    std::uint64_t offset, size;  // in the tensor's payload
};

}  // namespace

std::vector<ttnn::Tensor> upload_pack_tensors(
    ttnn::MeshDevice& device, const DevicePack& pack, std::span<const PackTensor* const> tensors) {
    std::vector<tt::tt_metal::TensorSpec> specs;
    specs.reserve(tensors.size());
    std::vector<Piece> pieces;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const PackTensor& t = *tensors[i];
        specs.push_back(upload_spec(t));
        // Whole pages per piece, so no region splits a tile.
        const std::uint64_t page = specs.back().compute_page_size_bytes();
        const std::uint64_t piece = std::max<std::uint64_t>(1, kPieceBytes / page) * page;
        for (std::uint64_t done = 0; done < t.bytes.size; done += piece) {
            pieces.push_back({.tensor = i, .offset = done, .size = std::min(piece, t.bytes.size - done)});
        }
    }
    std::vector<ttnn::Tensor> out;
    out.reserve(tensors.size());
    const auto create_through = [&](std::size_t i) {  // in order, each before its first piece, as one by one would
        while (out.size() <= i) {
            out.push_back(ttnn::create_device_tensor(specs[out.size()], &device));
        }
    };
    // The read of piece k + 1 (only DevicePack::read, thread-safe; no ttnn off this thread) overlaps the copy of
    // piece k. A write may keep reading the host buffer after it returns (the pinned path), so piece k + 1 goes
    // into the buffer of piece k - 1, whose queue finished before step k began.
    std::array<io::AlignedBuffer, 2> bufs;  // outlive `next`, whose destructor waits for the read
    const auto read = [&](std::size_t k) {
        const PackTensor& t = *tensors[pieces[k].tensor];
        return std::async(std::launch::async, [&pack, &t, p = pieces[k], &buf = bufs[k % 2]] {
            return pack.read({.file = t.bytes.file, .offset = t.bytes.offset + p.offset, .size = p.size}, buf);
        });
    };
    auto& queue = device.mesh_command_queue(0);
    std::future<std::span<const std::byte>> next;
    if (!pieces.empty()) {
        next = read(0);
    }
    for (std::size_t k = 0; k < pieces.size(); ++k) {
        const std::span<const std::byte> bytes = next.get();
        if (k + 1 < pieces.size()) {
            next = read(k + 1);
        }
        const Piece& p = pieces[k];
        create_through(p.tensor);
        ttnn::copy_to_device(queue, bytes.data(), out[p.tensor], tt::tt_metal::BufferRegion(p.offset, p.size));
        tt::tt_metal::distributed::Finish(queue);
    }
    if (!tensors.empty()) {
        create_through(tensors.size() - 1);
    }
    return out;
}

ttnn::Tensor upload_pack_tensor(ttnn::MeshDevice& device, const DevicePack& pack, const PackTensor& t) {
    const PackTensor* one = &t;
    return std::move(upload_pack_tensors(device, pack, std::span(&one, 1)).front());
}

std::pair<ttnn::Tensor, ttnn::Tensor> upload_pack_tensor_split(
    ttnn::MeshDevice& device, const DevicePack& pack, const PackTensor& t) {
    if (t.layout.row_major() || t.shape.size() != 3 || to_data_type(t.format) != ttnn::DataType::FLOAT32) {
        throw std::invalid_argument("upload: " + t.name + " is not a tiled fp32 [B, R, C] tensor");
    }
    const tt::tt_metal::TensorSpec spec = tile_spec(logical_shape(t), ttnn::DataType::BFLOAT16);
    const std::uint64_t half = spec.compute_packed_buffer_size_bytes();
    if (2 * half != t.bytes.size) {
        throw std::invalid_argument(
            "upload: " + t.name + ": two bf16 halves of " + std::to_string(half) + " B differ from the payload of " +
            std::to_string(t.bytes.size) + " B");
    }
    io::AlignedBuffer buf;
    const auto bytes = pack.read(t.bytes, buf);
    const std::size_t n = bytes.size() / sizeof(float);
    std::vector<float> values(n);
    std::memcpy(values.data(), bytes.data(), bytes.size());
    std::vector<std::uint16_t> hi(n), lo(n);
    hc::split_bf16(values, hi, lo);
    std::pair<ttnn::Tensor, ttnn::Tensor> out{
        ttnn::create_device_tensor(spec, &device), ttnn::create_device_tensor(spec, &device)};
    auto& queue = device.mesh_command_queue(0);
    ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(hi.data()), out.first, std::nullopt);
    ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(lo.data()), out.second, std::nullopt);
    tt::tt_metal::distributed::Finish(queue);  // before hi and lo go
    return out;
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
    std::vector<const PackTensor*> picked;
    for (const PackTensor& t : pack.tensors()) {
        const std::optional<int> layer = uploaded_layer(t.name);
        if (layer && *layer >= 0) {
            ++layer_counts_[*layer].first;
        }
        if (!layer || (*layer < 0 && !top) ||
            (*layer >= 0 && layers && std::find(layers->begin(), layers->end(), *layer) == layers->end())) {
            continue;
        }
        if (split_on_upload(t.name)) {
            auto [hi, lo] = upload_pack_tensor_split(device, pack, t);
            tensors_.emplace(t.name + ".hi", std::move(hi));
            tensors_.emplace(t.name + ".lo", std::move(lo));
        } else {
            picked.push_back(&t);
        }
        if (*layer >= 0) {
            ++layer_counts_[*layer].second;
        }
    }
    std::vector<ttnn::Tensor> uploaded = upload_pack_tensors(device, pack, picked);
    for (std::size_t i = 0; i < picked.size(); ++i) {
        tensors_.emplace(picked[i]->name, std::move(uploaded[i]));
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
