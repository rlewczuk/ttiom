// SPDX-License-Identifier: Apache-2.0

// HC on the host: the bf16 split of the hc_*_fn projection's operands, its expected bits from bit arithmetic here.

#include <doctest/doctest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>

#include "dense/hc.hpp"

namespace hc = ttiom::dense::hc;

namespace {

float from_bits(std::uint32_t b) { return std::bit_cast<float>(b); }

struct Split {
    std::uint16_t hi, lo;
};

Split split_one(float v) {
    std::array<std::uint16_t, 1> hi{}, lo{};
    hc::split_bf16(std::span(&v, 1), hi, lo);
    return {hi[0], lo[0]};
}

}  // namespace

TEST_CASE("split_bf16 rounds hi and lo to nearest even") {
    // A tie below an even hi stays; a tie below an odd hi rounds up; the lo half takes the exact remainder.
    CHECK(split_one(from_bits(0x3F808000U)).hi == 0x3F80U);
    CHECK(split_one(from_bits(0x3F818000U)).hi == 0x3F82U);
    // 1 + 2^-8 exactly: the remainder 2^-8 is lo, bf16 0x3B80.
    {
        const Split s = split_one(from_bits(0x3F808000U));
        CHECK(s.lo == 0x3B80U);
    }
    // 0x3F818000 → hi 1.015625 (0x3F82), remainder −2^-8 → lo 0xBB80.
    CHECK(split_one(from_bits(0x3F818000U)).lo == 0xBB80U);
    // Just above the tie rounds up; the remainder −(2^-8 − 2^-23) is negative and rounds to −2^-8 in bf16.
    {
        const Split s = split_one(from_bits(0x3F808001U));
        CHECK(s.hi == 0x3F81U);
        CHECK(s.lo == 0xBB80U);
    }
    // A carry into the exponent: 0x3F7FFFFF → 1.0; remainder −2^-24, exact in bf16 (0xB380).
    {
        const Split s = split_one(from_bits(0x3F7FFFFFU));
        CHECK(s.hi == 0x3F80U);
        CHECK(s.lo == 0xB380U);
    }
    // −0: hi −0, lo +0 (−0 − −0 = +0).
    {
        const Split s = split_one(-0.0f);
        CHECK(s.hi == 0x8000U);
        CHECK(s.lo == 0x0000U);
    }
    // Negative values mirror the positive ones.
    {
        const Split s = split_one(from_bits(0xBF818000U));
        CHECK(s.hi == 0xBF82U);
        CHECK(s.lo == 0x3B80U);
    }
    // lo's own rounding: v = 1 + 2^-9 + 2^-16 + 2^-23 keeps hi 1.0; v − hi = 2^-9 + 2^-16 + 2^-23 (bits 0x3B010200)
    // needs 15 significand bits, and bf16 rounds it down to 2^-9 + 2^-16 (0x3B01).
    {
        const Split s = split_one(from_bits(0x3F804081U));
        CHECK(s.hi == 0x3F80U);
        CHECK(s.lo == 0x3B01U);
    }
    // An ordinary value reconstructs to within lo's rounding: |v − (hi + lo)| ≤ 2^-17 |v|.
    for (const float v : {3.14159265f, -2.7182818f, 1e-30f, -6.5e4f, 0.1f}) {
        CAPTURE(v);
        const Split s = split_one(v);
        const double back = static_cast<double>(from_bits(std::uint32_t{s.hi} << 16)) +
                            static_cast<double>(from_bits(std::uint32_t{s.lo} << 16));
        CHECK(std::abs(back - v) <= std::ldexp(std::abs(static_cast<double>(v)), -17));
    }
}
