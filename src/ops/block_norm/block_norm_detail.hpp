// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops::detail {

// ttiom::ops::block_norm at `chunks` W chunks (0: the default, block_norm_partition), for opbench's sweep.
void block_norm(
    const ttnn::Tensor& in, const ttnn::Tensor& weight, float eps, const ttnn::Tensor& out, std::uint32_t chunks);

}  // namespace ttiom::ops::detail
