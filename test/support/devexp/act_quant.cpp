// SPDX-License-Identifier: Apache-2.0
// Port of DeepSeek-V4.1-Flash-1017 inference/kernel.py (act_quant), MIT,
//   sha256 1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455. See THIRD_PARTY_NOTICES.md.

#include "act_quant.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace ttiom::test::devexp {

namespace {

constexpr std::size_t kBlock = 32;
constexpr float kE4m3Max = 448.0F;

// fast_pow2(fast_log2_ceil(p)) of kernel.py 22-33, on the fp32 bits.
float pow2_ceil(float p) {
    const auto bits = std::bit_cast<std::uint32_t>(p);
    const int k = static_cast<int>((bits >> 23) & 0xFFU) - 127 + ((bits & 0x7FFFFFU) != 0 ? 1 : 0);
    return std::bit_cast<float>(static_cast<std::uint32_t>(k + 127) << 23);
}

// The E4M3 value nearest to q (|q| <= 448), ties to even; subnormals step 2^-9 below 2^-6.
float e4m3(float q) {
    const float a = std::fabs(q);
    int exponent = 0;
    std::frexp(a, &exponent);  // a = m * 2^exponent, m in [0.5, 1)
    const int step_log2 = a < 0x1p-6F ? -9 : exponent - 1 - 3;
    const float rounded = std::ldexp(std::nearbyint(std::ldexp(a, -step_log2)), step_log2);
    return std::copysign(rounded, q);
}

}  // namespace

float bf16_to_float(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16); }

std::uint16_t float_to_bf16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t rounding = 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>((bits + rounding) >> 16);
}

float round_bf16(float value) { return bf16_to_float(float_to_bf16(value)); }

std::vector<float> act_quant_fp8(std::span<const float> x) {
    if (x.size() % kBlock != 0) {
        throw std::invalid_argument("act_quant_fp8: the size is not a multiple of 32");
    }
    const float inv448 = 1.0F / 448.0F;  // kernel.py's Python constant, as fp32
    std::vector<float> y(x.size());
    for (std::size_t b = 0; b < x.size(); b += kBlock) {
        float amax = 0.0F;
        for (std::size_t i = 0; i < kBlock; ++i) {
            amax = std::max(amax, std::fabs(x[b + i]));
        }
        const float s = pow2_ceil(std::max(amax, 1e-4F) * inv448);
        for (std::size_t i = 0; i < kBlock; ++i) {
            y[b + i] = round_bf16(e4m3(std::clamp(x[b + i] / s, -kE4m3Max, kE4m3Max)) * s);
        }
    }
    return y;
}

std::vector<std::uint16_t> act_quant_fp8(std::span<const std::uint16_t> x) {
    std::vector<float> values(x.size());
    std::transform(x.begin(), x.end(), values.begin(), bf16_to_float);
    const std::vector<float> rounded = act_quant_fp8(std::span<const float>(values));
    std::vector<std::uint16_t> y(x.size());
    std::transform(rounded.begin(), rounded.end(), y.begin(), float_to_bf16);
    return y;
}

}  // namespace ttiom::test::devexp
