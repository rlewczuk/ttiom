// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

struct SinkhornParams {
    std::array<float, 3> scale;  // hc_*_scale
    std::array<float, 24> base;  // hc_*_base
    std::uint32_t iters;         // hc_sinkhorn_iters (20)
    float eps;                   // hc_eps (1e-6)
};

// Per row r < R of mixes (kernel.py 406-474, in its order, fp32 throughout):
//   pre[r, j]  = sigmoid(mixes[r, j] * scale[0] + base[j]) + eps,              j < 4
//   post[r, j] = 2 * sigmoid(mixes[r, 4 + j] * scale[1] + base[4 + j]),       j < 4
//   comb[r, 4i + k] from c[i][k] = mixes[r, 8 + 4i + k] * scale[2] + base[8 + 4i + k]:
//     row softmax with the row max subtracted, then + eps; then c /= (column sum + eps);
//     then iters - 1 times: c /= (row sum + eps), c /= (column sum + eps).
// Enqueued on CQ0; allocates nothing; writes every row of the outputs, the padding rows included.
//
// | Tensor    | Shape                                      | Dtype   | Layout | Memory                  |
// |-----------|--------------------------------------------|---------|--------|-------------------------|
// | mixes     | [1, 1, R, 24] (padded to 32 columns)       | FLOAT32 | TILE   | interleaved, DRAM or L1 |
// | pre, post | [1, 1, R, 128]                             | FLOAT32 | TILE   | interleaved, DRAM or L1 |
// | comb      | [1, 1, R, 512], c = 4i + k for comb[i][k]  | FLOAT32 | TILE   | interleaved, DRAM or L1 |
//
// Column pitch 32: an output's column c (pre[r, c], c = 4i + k for comb) is element column 32c, i.e. column 0 of
// tile c of its tile row, so each is a tile-aligned slice; every other element is written 0.
// R >= 32 is a multiple of 32; iters >= 1. mixes' pad columns 24-31 are ignored. The four tensors are distinct buffers
// on one device. iters and eps are compiled into the program; scale and base are runtime arguments, so calls that
// differ only in them share one program, and a trace replays the captured values. NaN and Inf inputs are outside the
// contract.
void split_sinkhorn(
    const ttnn::Tensor& mixes,
    const SinkhornParams&,
    const ttnn::Tensor& pre,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb);

}  // namespace ttiom::ops
