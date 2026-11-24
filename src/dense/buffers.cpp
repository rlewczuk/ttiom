// SPDX-License-Identifier: Apache-2.0

#include "dense/buffers.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <utility>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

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
    R_(R) {
    sets_.emplace_back();
}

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

void Buffers::add_chunk_sets(int extra) {
    if (!roles_.empty()) {
        throw std::logic_error("buffers: chunk sets are already added");
    }
    if (extra < 0) {
        throw std::invalid_argument("buffers: a negative number of chunk sets");
    }
    // Every top-512 name binds to one tensor per extra set: only one KV Group's is live at a time (§ 4.4).
    std::vector<std::size_t> topk;
    const auto role = [&](ttnn::Tensor& t) {
        roles_.push_back(&t);
        sets_[0].push_back(t);
    };
    role(streams_mid);
    role(x_fp8);
    for (const char* name : {"ffn_mix_post", "ffn_mix_comb", "pre_mix", "shared_out", "attn.candidates"}) {
        if (const auto it = shared_.find(name); it != shared_.end()) {
            role(it->second);
        }
    }
    for (auto& [name, t] : shared_) {
        if (name.starts_with("attn.topk512.")) {
            topk.push_back(roles_.size());
            role(t);
        }
    }
    const auto copy_of = [](const ttnn::Tensor& src) {
        ttnn::Tensor dst = ttnn::create_device_tensor(src.tensor_spec(), src.device());
        ttnn::copy(src, dst);
        return dst;
    };
    for (int c = 1; c <= extra; ++c) {
        std::vector<ttnn::Tensor> set;
        set.reserve(roles_.size());
        for (std::size_t i = 0; i < roles_.size(); ++i) {
            const bool shared_topk =
                !topk.empty() && i > topk.front() && std::find(topk.begin(), topk.end(), i) != topk.end();
            set.push_back(shared_topk ? set[topk.front()] : copy_of(sets_[0][i]));
        }
        sets_.push_back(std::move(set));
    }
}

void Buffers::bind_chunk(int c) {
    if (c < 0 || c >= chunk_sets()) {
        throw std::out_of_range("buffers: chunk set " + std::to_string(c) + " of " + std::to_string(chunk_sets()));
    }
    if (c == bound_) {
        return;
    }
    const std::vector<ttnn::Tensor>& set = sets_[static_cast<std::size_t>(c)];
    for (std::size_t i = 0; i < roles_.size(); ++i) {
        *roles_[i] = set[i];
    }
    bound_ = c;
}

}  // namespace ttiom::dense
