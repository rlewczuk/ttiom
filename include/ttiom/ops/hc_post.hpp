// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

// HC's post step (hc::post) in one multi-core program, for j = 0..3 and every row r < R and column c < W:
//   out[r, j·W + c] = post_mix[r, 32·j] · x[r, c] + Σ_i comb[r, 32·(4i + j)] · residual[r, i·W + c],
// the terms added in the order post · x, then i = 0..3, in fp32: the same SFPU operations on the same operands as
// the TTNN composite's multiply and addcmuls (test/ops/hc_reference), so the output equals it bit for bit. Enqueued
// on CQ0; allocates nothing.
//
// | Tensor   | Shape                                    | Dtype               | Layout | Memory                  |
// |----------|------------------------------------------|---------------------|--------|-------------------------|
// | x        | [1, 1, R, W]                             | BFLOAT16 or FLOAT32 | TILE   | interleaved, DRAM or L1 |
// | residual | [1, 1, R, 4·W], stream i in columns i·W  | FLOAT32             | TILE   | interleaved, DRAM or L1 |
// | post_mix | [1, 1, R, 128], element columns 32j read | FLOAT32             | TILE   | interleaved, DRAM or L1 |
// | comb     | [1, 1, R, 512], element columns 32k read | FLOAT32             | TILE   | interleaved, DRAM or L1 |
// | out      | [1, 1, R, 4·W], preallocated             | FLOAT32             | TILE   | interleaved, DRAM or L1 |
//
// R >= 32 and W are multiples of 32; the mixes are at split_sinkhorn's column pitch (comb column k = 4i + j), their
// other elements ignored. The five tensors are distinct buffers on one device (out never aliases residual). NaN and
// Inf are outside the contract. Invalid calls throw, naming the tensor.
void hc_post(
    const ttnn::Tensor& x,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post_mix,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& out);

}  // namespace ttiom::ops
