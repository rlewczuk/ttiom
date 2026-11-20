// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

// An RMSNorm with a bf16 output (dense::block_norm's, model.py 281-293), in multi-core programs:
//   out[r, c] = bf16(weight[c] · (in[r, c] · rsqrt(Σ_k in[r, k]² · fp32(1/W) + eps))),
// everything before the rounding (to nearest even) in fp32 on the SFPU, in torch's order: the statistic, x · s, then
// · weight. W is split into chunks over the cores; the chunks' row sums are added on one reducer core per 32-row tile
// in a fixed order that depends on (W, the core grid) alone (Reproducible Mode), so a row's result is the same at
// every R and at every row index of its tile (one row-sum tree for every row). Enqueued on CQ0; allocates nothing
// (partials and scales travel between the cores' L1); `eps` is compiled into the program, the buffer addresses are
// runtime arguments, so a program-cache hit and a trace replay work.
//
// | Tensor | Shape                                      | Dtype    | Layout | Memory                  |
// |--------|--------------------------------------------|----------|--------|-------------------------|
// | in     | [1, 1, R, W]                               | FLOAT32  | TILE   | interleaved, DRAM or L1 |
// | weight | [1, W] (only row 0 of each tile is read)   | BFLOAT16 | TILE   | interleaved, DRAM or L1 |
// | out    | [1, 1, R, W], preallocated                 | BFLOAT16 | TILE   | interleaved, DRAM or L1 |
//
// weight is a Pack norm weight as Weights uploads it. R >= 32 and W >= 32 are multiples of 32. One program (launch)
// per run of up to 32 × the device's compute cores rows (3,520 on the p150a's 110), with one reducer core per row tile,
// enqueued in order; R <= 32 × the cores is one launch. The three tensors are distinct buffers on one device.
// std::invalid_argument, naming the tensor, for any other shape, dtype, layout or memory, or aliased tensors. NaN and
// Inf inputs are outside the contract.
void block_norm(const ttnn::Tensor& in, const ttnn::Tensor& weight, float eps, const ttnn::Tensor& out);

}  // namespace ttiom::ops
