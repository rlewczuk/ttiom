// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

// HC's pre-mix (hc::pre) in one multi-core program, for every row r < R and column c < W:
//   out[r, c] = Σ_s pre_mix[r, 32·s] · streams[r, s·W + c],
// the terms added in the order s = 0..3, in fp32: the same SFPU operations on the same operands as the TTNN
// composite's multiply and addcmuls (test/ops/hc_reference), so the output equals it bit for bit. Enqueued on CQ0;
// allocates nothing.
//
// | Tensor  | Shape                                    | Dtype   | Layout | Memory                  |
// |---------|------------------------------------------|---------|--------|-------------------------|
// | streams | [1, 1, R, 4·W], stream s in columns s·W  | FLOAT32 | TILE   | interleaved, DRAM or L1 |
// | pre_mix | [1, 1, R, 128], element columns 32s read | FLOAT32 | TILE   | interleaved, DRAM or L1 |
// | out     | [1, 1, R, W], preallocated               | FLOAT32 | TILE   | interleaved, DRAM or L1 |
//
// R >= 32 and W are multiples of 32; the mix is at split_sinkhorn's column pitch, its other elements ignored. The
// three tensors are distinct buffers on one device. NaN and Inf are outside the contract. Invalid calls throw, naming
// the tensor.
void hc_pre(const ttnn::Tensor& streams, const ttnn::Tensor& pre_mix, const ttnn::Tensor& out);

}  // namespace ttiom::ops
