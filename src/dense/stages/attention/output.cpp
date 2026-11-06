// SPDX-License-Identifier: Apache-2.0

#include "dense/stages/attention/output.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/transformer/sdpa/sparse_sdpa.hpp>

#include "dense/stages/attention/common.hpp"

namespace ttiom::dense::attn {

ttnn::Tensor scaled_sink(ttnn::MeshDevice& device, std::span<const float> attn_sink) {
    if (attn_sink.size() != kHeads) {
        throw std::invalid_argument("scaled_sink: an attn_sink of " + std::to_string(attn_sink.size()) + " heads");
    }
    std::vector<bfloat16> host(kHeads);
    for (std::size_t h = 0; h < host.size(); ++h) {
        host[h] = bfloat16(attn_sink[h] / kScale);  // bfloat16(float) rounds to nearest even
    }
    return upload(device, std::move(host), ttnn::Shape({1, 1, 1, kHeads}), ttnn::DataType::BFLOAT16);
}

ttnn::Tensor attend(const ttnn::Tensor& q, const ttnn::Tensor& kv, const ttnn::Tensor& list, const ttnn::Tensor& sink) {
    return ttnn::transformer::sparse_sdpa(
        q,
        kv,
        list,
        kHeadDim,
        ttnn::transformer::SparseKVFormat::BF16,
        kScale,
        128,
        compute_config(tt::tt_metal::MathFidelity::HiFi4),
        std::nullopt,
        std::nullopt,
        std::nullopt,
        false,
        sink);
}

}  // namespace ttiom::dense::attn
