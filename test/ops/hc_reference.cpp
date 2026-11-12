// SPDX-License-Identifier: Apache-2.0

#include "hc_reference.hpp"

#include <optional>
#include <stdexcept>
#include <vector>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/hc.hpp"
#include "dense/stages/compute_config.hpp"

namespace ttiom::test::hc_reference {

namespace {

constexpr std::uint32_t kN = 4;  // hc_mult

// Stream s of the [1,1,R,4·W] streams, [1,1,R,W], a slice.
ttnn::Tensor stream(const ttnn::Tensor& streams, std::uint32_t s) {
    const auto R = streams.logical_shape()[-2];
    const auto W = streams.logical_shape()[-1] / kN;
    return ttnn::slice(
        streams,
        ttsl::SmallVector<std::uint32_t>{0, 0, 0, s * W},
        ttsl::SmallVector<std::uint32_t>{1, 1, R, (s + 1) * W},
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

// hi = bf16(x), lo = bf16(x − hi) on the device (typecast and an fp32 subtract).
void split(const ttnn::Tensor& x, const ttnn::Tensor& hi, const ttnn::Tensor& lo) {
    ttnn::typecast(x, ttnn::DataType::BFLOAT16, std::nullopt, hi);
    // x − hi with both operands fp32: with hi's bf16 tensor as the second operand, the subtract reads x at TF32.
    ttnn::subtract(x, ttnn::typecast(hi, ttnn::DataType::FLOAT32), ttnn::DataType::BFLOAT16, std::nullopt, lo);
}

}  // namespace

ttnn::Tensor column(const ttnn::Tensor& mix, std::uint32_t c) {
    const auto R = mix.logical_shape()[-2];
    if (mix.logical_shape()[-1] % dense::hc::kColumnPitch != 0) {
        throw std::invalid_argument("hc_reference::column: the mix's width is not a multiple of the column pitch");
    }
    const std::uint32_t e = c * dense::hc::kColumnPitch;
    return ttnn::slice(
        mix,
        ttsl::SmallVector<std::uint32_t>{0, 0, 0, e},
        ttsl::SmallVector<std::uint32_t>{1, 1, R, e + 1},
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

void pre(const ttnn::Tensor& streams, const ttnn::Tensor& mix, const ttnn::Tensor& out) {
    ttnn::multiply(stream(streams, 0), column(mix, 0), std::nullopt, std::nullopt, out);
    for (std::uint32_t s = 1; s < kN; ++s) {
        ttnn::addcmul(out, stream(streams, s), column(mix, s), 1.0f, std::nullopt, out);
    }
}

void post(
    const ttnn::Tensor& x,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& out) {
    // The input stream loop is outermost, so each residual stream is sliced once; every y_j still adds its terms in
    // the order post · x, then i = 0..3.
    std::vector<ttnn::Tensor> y;
    y.reserve(kN);
    for (std::uint32_t j = 0; j < kN; ++j) {
        y.push_back(ttnn::multiply(x, column(post, j), ttnn::DataType::FLOAT32));
    }
    for (std::uint32_t i = 0; i < kN; ++i) {
        const ttnn::Tensor r = stream(residual, i);
        for (std::uint32_t j = 0; j < kN; ++j) {
            ttnn::addcmul(y[j], r, column(comb, (kN * i) + j), 1.0f, std::nullopt, y[j]);
        }
    }
    ttnn::copy(ttnn::concat(y, -1), out);
}

void mix_projection(
    const ttnn::Tensor& streams,
    const ttnn::Tensor& fn_hi,
    const ttnn::Tensor& fn_lo,
    float norm_eps,
    const ttnn::Tensor& x_hi,
    const ttnn::Tensor& x_lo,
    const ttnn::Tensor& out) {
    split(streams, x_hi, x_lo);
    const auto project = [](const ttnn::Tensor& a, const ttnn::Tensor& b, const std::optional<ttnn::Tensor>& o) {
        return ttnn::linear(
            a,
            b,
            std::nullopt,
            false,
            false,
            std::nullopt,
            ttnn::DataType::FLOAT32,
            std::nullopt,
            std::nullopt,
            dense::matmul_config(tt::tt_metal::MathFidelity::HiFi4),
            std::nullopt,
            std::nullopt,
            o);
    };
    project(x_hi, fn_hi, out);
    ttnn::add(out, project(x_hi, fn_lo, std::nullopt), std::nullopt, std::nullopt, out);
    ttnn::add(out, project(x_lo, fn_hi, std::nullopt), std::nullopt, std::nullopt, out);
    ttnn::multiply(out, dense::hc::rms_scale(streams, norm_eps), std::nullopt, std::nullopt, out);
}

}  // namespace ttiom::test::hc_reference
