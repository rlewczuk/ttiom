// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

// What the attention files share: the compute configs of docs/architecture.md § 3.9, device tensors built from
// host values at open, and the head split and probe copy of q (the stage's and the indexer's).
namespace ttiom::dense::attn {

// math_approx_mode off, fp32 accumulation and packer L1 accumulation everywhere (ARCH § 3.9).
inline ttnn::ComputeKernelConfig compute_config(tt::tt_metal::MathFidelity fidelity) {
    return {.math_fidelity = fidelity, .math_approx_mode = false, .fp32_dest_acc_en = true, .packer_l1_acc = true};
}

// A DRAM-interleaved device tensor holding `host` (row-major values; tilized for TILE).
template <class T>
ttnn::Tensor upload(
    ttnn::MeshDevice& device,
    std::vector<T> host,
    const ttnn::Shape& shape,
    ttnn::DataType dtype,
    ttnn::Layout layout = ttnn::Layout::ROW_MAJOR) {
    const tt::tt_metal::TensorSpec spec(
        shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(std::move(host), spec, &device);
}

// [1, 1, R, W], every value v.
template <class T>
ttnn::Tensor filled(ttnn::MeshDevice& device, int R, int W, T v, ttnn::DataType dtype, ttnn::Layout layout) {
    return upload(
        device,
        std::vector<T>(static_cast<std::size_t>(R) * W, v),
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(W)}),
        dtype,
        layout);
}

// [1,1,R,H·D] bf16 TILE → `out` [1,H,R,D] TILE, heads in column order. Q only (no K or V heads): the op still takes
// three outputs, and writes none but the first.
inline void split_heads(const ttnn::Tensor& x, int heads, const ttnn::Tensor& out) {
    ttnn::experimental::nlp_create_qkv_heads(
        x, std::nullopt, heads, 0, false, false, std::nullopt, std::vector<std::optional<ttnn::Tensor>>{out, out, out});
}

// A head-major [1,H,R,D] tensor as the golden [1,1,R,H·D] ROW_MAJOR, for a probe only (ATTN plan.md Decision 5). In
// ROW_MAJOR: a TILE permute and reshape at R = 2,048 cost ~18 s of host work on their first call.
inline ttnn::Tensor probe_copy(const ttnn::Tensor& x) {
    const auto& s = x.logical_shape();
    const ttnn::Tensor rm = x.layout() == ttnn::Layout::ROW_MAJOR ? x : ttnn::untilize(x);
    return ttnn::reshape(
        ttnn::permute(rm, ttsl::SmallVector<int64_t>{0, 2, 1, 3}), ttnn::Shape({1, 1, s[2], s[1] * s[3]}));
}

}  // namespace ttiom::dense::attn
