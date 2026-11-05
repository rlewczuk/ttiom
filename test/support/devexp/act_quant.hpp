// SPDX-License-Identifier: Apache-2.0

// A host port of the FP8 activation rounding of the checkpoint's kernel.py (act_quant, 40-124, with
// scale_fmt "ue8m0" and inplace=True), in IEEE fp32, bit for bit with the GPU's.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace ttiom::test::devexp {

float bf16_to_float(std::uint16_t bits);
// Round to nearest even (NaN is outside the contract).
std::uint16_t float_to_bf16(float value);
float round_bf16(float value);

// act_quant(x, 32, "ue8m0", float8_e8m0fnu, inplace=True) on bf16 bits; x.size() a multiple of 32.
// Per block of 32: amax = max(|x|, 1e-4), s = 2^ceil(log2(amax * fp32(1/448))), y = bf16(E4M3(clamp(x / s,
// +-448)) * s), E4M3 rounded to nearest even with the sign of zero kept. NaN and Inf are outside the contract.
std::vector<std::uint16_t> act_quant_fp8(std::span<const std::uint16_t> x);
// The same on bf16-exact fp32 values.
std::vector<float> act_quant_fp8(std::span<const float> x);

}  // namespace ttiom::test::devexp
