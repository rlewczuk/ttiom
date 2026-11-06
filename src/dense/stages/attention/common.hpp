// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

// What the attention files share: the compute configs of docs/architecture.md § 3.9 and device tensors built from
// host values at open.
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

}  // namespace ttiom::dense::attn
