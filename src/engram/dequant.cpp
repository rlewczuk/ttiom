// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "ttiom/engram/lookup.hpp"

namespace ttiom::engram {

namespace {

constexpr int kBlock = 32;  // values per E8M0 scale

// Every E4M3fn code: 1 sign, 4 exponent (bias 7), 3 mantissa bits; S.1111.111 is NaN, there is no infinity.
const std::array<float, 256>& e4m3_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (unsigned c = 0; c < 256; ++c) {
            const unsigned e = (c >> 3) & 15, m = c & 7;
            float v = std::ldexp(e ? 1.0f + static_cast<float>(m) / 8 : static_cast<float>(m) / 8, e ? int(e) - 7 : -6);
            if ((c & 0x7F) == 0x7F) {
                v = std::numeric_limits<float>::quiet_NaN();
            }
            t[c] = c & 0x80 ? -v : v;
        }
        return t;
    }();
    return table;
}

// E8M0 e: 2^(e - 127), exact (e = 0 is a subnormal fp32); 255 is NaN.
const std::array<float, 256>& e8m0_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int e = 0; e < 256; ++e) {
            t[e] = e == 255 ? std::numeric_limits<float>::quiet_NaN() : std::ldexp(1.0f, e - 127);
        }
        return t;
    }();
    return table;
}

// fp32 → bf16, round to nearest even; NaN stays a (quiet) NaN, which the plain carry could turn into infinity.
bfloat16 bf16_rne(float v) {
    const auto u = std::bit_cast<std::uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return std::bit_cast<bfloat16>(static_cast<std::uint16_t>((u >> 16) | 0x0040u));
    }
    return std::bit_cast<bfloat16>(static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16));
}

}  // namespace

void dequantize_row(std::span<const std::byte, engram_row_bytes> row, std::span<bfloat16, kRowValues> out) {
    const auto& values = e4m3_table();
    const auto& scales = e8m0_table();
    for (int b = 0; b < kRowValues / kBlock; ++b) {
        const float scale = scales[std::to_integer<unsigned>(row[kRowValues + b])];
        for (int i = b * kBlock; i < (b + 1) * kBlock; ++i) {
            out[i] = bf16_rne(values[std::to_integer<unsigned>(row[i])] * scale);
        }
    }
}

}  // namespace ttiom::engram
