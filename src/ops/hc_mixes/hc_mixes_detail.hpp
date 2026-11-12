// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops::detail {

// ttiom::ops::hc_mixes at `chunks` K chunks (0: the grid's default, hc_mixes_partition), for opbench's sweep.
void hc_mixes(
    const ttnn::Tensor& streams,
    const ttnn::Tensor& fn_hi,
    const ttnn::Tensor& fn_lo,
    float norm_eps,
    const ttnn::Tensor& mixes,
    std::uint32_t chunks);

}  // namespace ttiom::ops::detail
