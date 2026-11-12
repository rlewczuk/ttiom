// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

// The TTNN composites that HC ran on before its device ops (hc_pre, hc_post, hc_mixes), kept unchanged as the
// references of the ops' bitwise tests and of opbench. Shapes and layouts as dense/hc.hpp's; outputs preallocated
// unless said otherwise.
namespace ttiom::test::hc_reference {

// Mix column c, [1,1,R,1] fp32 TILE: the tile-aligned slice of element columns [32c, 32c + 1).
// std::invalid_argument unless mix's width is a multiple of hc::kColumnPitch.
ttnn::Tensor column(const ttnn::Tensor& mix, std::uint32_t c);

// hc::pre: a multiply and 3 addcmuls, s = 0..3 in that order.
void pre(const ttnn::Tensor& streams, const ttnn::Tensor& mix, const ttnn::Tensor& out);

// hc::post: per output stream j, post[:, j] · x, then addcmuls over i = 0..3; concat, copy into out.
void post(
    const ttnn::Tensor& x,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& out);

// hc::mixes without its Sinkhorn split: split into x_hi/x_lo, x_hi·fn_hi + x_hi·fn_lo + x_lo·fn_hi at HiFi4 into
// fp32 `out` [1,1,R,24], then × hc::rms_scale(streams, norm_eps).
void mix_projection(
    const ttnn::Tensor& streams,
    const ttnn::Tensor& fn_hi,
    const ttnn::Tensor& fn_lo,
    float norm_eps,
    const ttnn::Tensor& x_hi,
    const ttnn::Tensor& x_lo,
    const ttnn::Tensor& out);

}  // namespace ttiom::test::hc_reference
