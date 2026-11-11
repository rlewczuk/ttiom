// SPDX-License-Identifier: Apache-2.0

// HC's default cases in dense_blocks (HC spec § Default cases): golden s2 at block 0 (the one-hot pre-mix) and block
// 1 (the lagged pre-mix after the Engram add), the pre-mix wiring between real blocks, replay = eager and no
// allocation, on the fixture's stack. dense_hc_full runs the same checks (hc_checks.hpp) at more layers and sets.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "block_checks.hpp"
#include "dense/hc.hpp"
#include "fixture.hpp"
#include "hc_checks.hpp"

using namespace ttiom::test::dense;
namespace hc = ttiom::dense::hc;

namespace {

// Golden `in` rows of layer 1, every other value scaled by √2 to fill all 24 significand bits (as check_split).
std::vector<float> full_mantissa_streams(const Golden& g, std::int64_t rows) {
    std::vector<float> v = g.rows(1, "in", 0, rows).data;
    for (std::size_t i = 0; i < v.size(); i += 2) {
        v[i] *= 1.4142135f;
    }
    return v;
}

// hc::split on the device equals split_bf16 bit for bit but for the sign of a zero, on golden `in` rows of layer 1
// (bf16 values, so lo is 0), every other one scaled by √2 to fill all 24 significand bits, and ties, −0, carries into
// the exponent, a subnormal neighbour and the largest finite value.
void check_split(const Golden& g, ttnn::MeshDevice& device) {
    constexpr std::uint32_t rows = 32;
    constexpr std::uint32_t width = kHc * kDim;
    std::vector<float> v = full_mantissa_streams(g, rows);
    constexpr std::array<std::uint32_t, 10> special{
        0x3F808000U,
        0x3F818000U,
        0x3F808001U,
        0x3F7FFFFFU,
        0x80000000U,
        0xBF818000U,
        0x00800001U,
        0x7F7FFFFFU,
        0x3F804081U,
        0xC2C80123U};
    for (std::size_t i = 0; i < special.size(); ++i) {
        v[(i * 997) + 5] = std::bit_cast<float>(special[i]);
    }
    std::vector<std::uint16_t> hi(v.size()), lo(v.size());
    hc::split_bf16(v, hi, lo);
    const ttnn::Tensor x = fp32_tile(v, rows, width, device);
    const tt::tt_metal::TensorSpec bf16(
        ttnn::Shape({1, 1, rows, width}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    const ttnn::Tensor dh = ttnn::create_device_tensor(bf16, &device);
    const ttnn::Tensor dl = ttnn::create_device_tensor(bf16, &device);
    hc::split(x, dh, dl);
    for (const auto& [name, got, want] : {std::tuple{"hi", &dh, &hi}, std::tuple{"lo", &dl, &lo}}) {
        const std::string half = name;
        CAPTURE(half);
        const std::vector<bfloat16> d = got->to_vector<bfloat16>();
        REQUIRE(d.size() == want->size());
        std::size_t differ = 0, first = 0;
        for (std::size_t i = 0; i < d.size(); ++i) {
            // The sign of a zero aside: the device's typecast turns −0 into +0, which no product or sum can see.
            const auto bits = std::bit_cast<std::uint16_t>(d[i]);
            const bool zeros = ((bits | (*want)[i]) & 0x7FFFU) == 0;
            if (bits != (*want)[i] && !zeros) {
                first = differ == 0 ? i : first;
                ++differ;
            }
        }
        CHECK_MESSAGE(
            differ == 0,
            differ,
            " differ, the first at ",
            first,
            ": value ",
            v[first],
            " device ",
            std::bit_cast<std::uint16_t>(d[first]),
            " host ",
            (*want)[first]);
    }
}

// The largest |got − want| / Σ|terms| over the values, against a host double reference (`want`, `scale` = Σ|terms|).
double worst_rel(std::span<const float> got, std::span<const double> want, std::span<const double> scale) {
    REQUIRE(got.size() == want.size());
    double worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (scale[i] > 0) {
            worst = std::max(worst, std::abs(static_cast<double>(got[i]) - want[i]) / scale[i]);
        }
    }
    return worst;
}

// hc::pre and hc::post keep the streams fp32 (HC spec § Numerics): at R = 32, on full-mantissa fp32 streams and layer
// 1's golden fp32 mixes, each output value is within 1e-6 · Σ|terms| of a host double reference. fp32's at most 9
// roundings stay below 9 · 2^-24 ≈ 5.4e-7; a TF32 operand (2^-11) or a bf16 stream (2^-8) misses by 400 × or more,
// which the golden bounds (5e-3, over REF's own bf16 roundings) cannot see. post's x is bf16, as attn_out is.
void check_pre_post(const Golden& g, ttnn::MeshDevice& device) {
    constexpr std::uint32_t rows = 32;
    constexpr std::size_t R = rows, W = kDim, S = kHc;
    const std::vector<float> streams = full_mantissa_streams(g, rows);
    const std::vector<float> pre_mix = g.rows(1, "attn.mix.pre", 0, rows).data;
    const std::vector<float> post_mix = g.rows(1, "attn.mix.post", 0, rows).data;
    const std::vector<float> comb = g.rows(1, "attn.mix.comb", 0, rows).data;
    REQUIRE(pre_mix.size() == R * S);
    REQUIRE(post_mix.size() == R * S);
    REQUIRE(comb.size() == R * S * S);
    // x: golden attn.out of layer 1, rounded to bf16 on the host so that the device's copy is the same values.
    std::vector<float> x = g.rows(1, "attn.out", 0, rows).data;
    {
        std::vector<std::uint16_t> hi(x.size()), lo(x.size());
        hc::split_bf16(x, hi, lo);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = std::bit_cast<float>(std::uint32_t{hi[i]} << 16);
        }
    }
    const auto at = [&](std::size_t r, std::size_t s, std::size_t c) { return streams[(r * S * W) + (s * W) + c]; };

    // pre: out = Σ_s mix[:, s] · stream s.
    std::vector<double> want(R * W, 0.0), scale(R * W, 0.0);
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t c = 0; c < W; ++c) {
            for (std::size_t s = 0; s < S; ++s) {
                const double t = static_cast<double>(pre_mix[(r * S) + s]) * at(r, s, c);
                want[(r * W) + c] += t;
                scale[(r * W) + c] += std::abs(t);
            }
        }
    }
    const ttnn::Tensor d_streams = fp32_tile(streams, rows, S * W, device);
    const ttnn::Tensor d_pre = fp32_tile(std::vector<float>(R * W), rows, W, device);
    const auto mix_tile = [&](const std::vector<float>& m, std::size_t n) {
        return fp32_tile(hc::to_columns(m, static_cast<int>(n)), rows, n * hc::kColumnPitch, device);
    };
    hc::pre(d_streams, mix_tile(pre_mix, S), d_pre);
    const double pre_worst = worst_rel(d_pre.to_vector<float>(), want, scale);

    // post: out stream j = post[:, j] · x + Σ_i comb[:, 4i+j] · stream i.
    want.assign(R * S * W, 0.0);
    scale.assign(R * S * W, 0.0);
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t j = 0; j < S; ++j) {
            for (std::size_t c = 0; c < W; ++c) {
                const std::size_t o = (r * S * W) + (j * W) + c;
                const double t0 = static_cast<double>(post_mix[(r * S) + j]) * x[(r * W) + c];
                want[o] = t0;
                scale[o] = std::abs(t0);
                for (std::size_t i = 0; i < S; ++i) {
                    const double t = static_cast<double>(comb[(r * S * S) + (S * i) + j]) * at(r, i, c);
                    want[o] += t;
                    scale[o] += std::abs(t);
                }
            }
        }
    }
    const ttnn::Tensor d_x = ttnn::typecast(fp32_tile(x, rows, W, device), ttnn::DataType::BFLOAT16);
    const ttnn::Tensor d_post = fp32_tile(std::vector<float>(R * S * W), rows, S * W, device);
    hc::post(d_x, d_streams, mix_tile(post_mix, S), mix_tile(comb, S * S), d_post);
    const double post_worst = worst_rel(d_post.to_vector<float>(), want, scale);

    std::clog << "HC: pre and post vs host double, largest |error| / sum |terms|: pre " << pre_worst << ", post "
              << post_worst << "\n";
    CHECK_MESSAGE(pre_worst <= 1e-6, "hc::pre off by ", pre_worst, " of its terms");
    CHECK_MESSAGE(post_worst <= 1e-6, "hc::post off by ", post_worst, " of its terms");
}

}  // namespace

// The golden cases read golden_run (block_checks.hpp), shared with FFN's and ATTN's: at 0 FFN's case pays for it, at 1
// ATTN's (~5.9 s quiet at load ~2, the device time of HC's composite stages in each step; HC's own ~4.3-5.4 s before,
// 002-ENGINE/DENSE/BLOCKS-ENTRY-SLOW, 002-ENGINE/DENSE/HC-GOLDEN-SLOW-OUTLIER); HC's cases then take ~0.3 s.
TEST_SUITE("hc") {
    TEST_CASE("HC: golden s2 at 0") {
        BlocksCase c;
        check_split(c->s2, c->stack.device());
        check_pre_post(c->s2, c->stack.device());
        check_rms_scale(c->s2, c->stack.device(), 32);
        check_hc_golden(*c, c->s2, 0, schedules_of("s2"));
    }

    TEST_CASE("HC: golden s2 at 1") {
        BlocksCase c;
        check_hc_golden(*c, c->s2, 1, schedules_of("s2"));
    }

    TEST_CASE("HC: pre-mix wiring") {
        BlocksCase c;
        const std::array<int, 4> from{0, 1, 2, 20};
        check_hc_lag(*c, from);
    }

    // Replay and allocation: one run each, shared with FFN's cases of the same name and the replay run with BLOCKS:
    // smoke (block_checks.hpp); the first case that asks pays for it (~4.6 s and ~3.1 s quiet).
    TEST_CASE("HC: replay equals eager") {
        BlocksCase c;
        check_replay(*c, "hc");
    }

    TEST_CASE("HC: no allocation") {
        BlocksCase c;
        check_no_allocation(*c);
    }
}
