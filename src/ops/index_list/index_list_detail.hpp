// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops::detail {

// ttiom::ops::index_list at `chunks` column chunks per row (0: the default, index_list_partition), for opbench's
// sweep.
void index_list(
    const ttnn::Tensor& slots,
    std::uint32_t ring_base,
    const ttnn::Tensor* picks,
    std::uint32_t compressed_base,
    const ttnn::Tensor& perm,
    const ttnn::Tensor& list,
    std::uint32_t chunks);

}  // namespace ttiom::ops::detail
