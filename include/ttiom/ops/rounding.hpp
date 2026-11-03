// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

// DeepSeek's activation rounding (kernel.py's act_quant and fp4_act_quant with inplace=True), bit-exact with
// ttiom.ref.rounding: each block of the last dim is quantized and dequantized, bf16 to bf16.
//
// input and output: BFLOAT16, TILE layout, interleaved in DRAM or L1, the same shape and memory config, the
// last dim a multiple of 32, rank >= 2. output is preallocated and may be input itself. Every row of every tile
// is rounded, padding rows included. No device allocation and no host transfer per call, so the ops run
// inside a Metal trace. NaN, Inf and subnormal inputs, and E8M0_per32 blocks with amax < 2^-120, are outside
// the contract.

enum class Fp4Scale {  // NOLINT(performance-enum-size): the declaration of the Spec
    E8M0_per32,        // fp4_act_quant(x, 32, True): indexer q and k
    E4M3_per16,        // fp4_act_quant(x, 16, True, scale_dtype=float8_e4m3fn): compressed KV latent
};

// act_quant(x, 32, "ue8m0", float8_e8m0fnu, inplace=True)
void round_fp8_e4m3(const ttnn::Tensor& input, const ttnn::Tensor& output);

void round_fp4_e2m1(const ttnn::Tensor& input, const ttnn::Tensor& output, Fp4Scale scale);

}  // namespace ttiom::ops
