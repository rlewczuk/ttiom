// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/sinkhorn.hpp"

namespace ttiom::ops::detail {

// ttiom::ops::split_sinkhorn at `cores_per_tile` cores a tile (0: the default, sinkhorn_partition), for opbench's
// sweep and the tests.
void split_sinkhorn(
    const ttnn::Tensor& mixes,
    const SinkhornParams&,
    const ttnn::Tensor& pre,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    std::uint32_t cores_per_tile);

}  // namespace ttiom::ops::detail
