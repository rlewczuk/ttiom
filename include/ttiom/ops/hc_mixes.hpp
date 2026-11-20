// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

// Block.hc_mixes before its Sinkhorn split (model.py 950-957), in multi-core programs:
//   mixes[r, c] = (Σ_k x[r,k] · fn[k,c]) · rsqrt(Σ_k x[r,k]² / K + norm_eps),   K = 20480, c < 24,
// the projection as x_hi·fn_hi + x_hi·fn_lo + x_lo·fn_hi of bf16 halves (docs/architecture.md § 3.9): x split on the
// SFPU (hi = bf16(x) to nearest even, lo = bf16(x − hi), as the composite's split), the products at HiFi4 into fp32, Σ
// x² and the scale in fp32 on the SFPU. K is split into chunks over the cores; the partial sums are added in fp32 on
// a projection reducer core per 32-row tile, with its Σ x² on a second core when the grid has room, in a fixed order
// that depends on the core grid alone (Reproducible Mode), so a row's result is the same at every R and at every
// row index of its tile (one row-sum tree for every row). Enqueued on CQ0;
// allocates nothing (the partials travel between the cores' L1); `norm_eps` is compiled into the program, the buffer
// addresses are runtime arguments, so a program-cache hit and a trace replay work.
//
// | Tensor       | Shape                                          | Dtype    | Layout | Memory                  |
// |--------------|------------------------------------------------|----------|--------|-------------------------|
// | streams (x)  | [1, 1, R, 20480]                               | FLOAT32  | TILE   | interleaved, DRAM or L1 |
// | fn_hi, fn_lo | [20480, 24] (kn, padded to 32)                 | BFLOAT16 | TILE   | interleaved DRAM        |
// | mixes        | [1, 1, R, 24] (padded to 32)                   | FLOAT32  | TILE   | interleaved, DRAM or L1 |
//
// fn_hi and fn_lo are Weights' hc_*_fn.hi and .lo; mixes is split_sinkhorn's input.
// R >= 32 is a multiple of 32. One program (launch) per run of up to 32 × the device's compute cores rows (3,520 on
// the p150a's 110), with one projection reducer core per row tile, enqueued in order; R <= 32 × the cores is one
// launch. mixes' pad columns 24-31 are unspecified. The four tensors are distinct buffers on one device.
// std::invalid_argument for any other shape, dtype, layout or memory, or aliased tensors. NaN and Inf inputs are
// outside the contract.
void hc_mixes(
    const ttnn::Tensor& streams,
    const ttnn::Tensor& fn_hi,
    const ttnn::Tensor& fn_lo,
    float norm_eps,
    const ttnn::Tensor& mixes);

}  // namespace ttiom::ops
