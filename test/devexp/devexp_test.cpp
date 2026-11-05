// SPDX-License-Identifier: Apache-2.0

#include "devexp_test.hpp"

#include <bit>
#include <cmath>
#include <stdexcept>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "act_quant.hpp"
#include "device_fixture.hpp"

namespace ttiom::test::devexp {

namespace {

tt::tt_metal::TensorSpec row_spec(ttnn::DataType dtype, int R) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(kDim)}),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
}

}  // namespace

ttnn::Tensor device_x(std::span<const float> x, int R) {
    if (x.size() > static_cast<std::size_t>(R) * kDim || x.size() % kDim != 0) {
        throw std::invalid_argument("device_x: x is not [rows <= R, 5120]");
    }
    std::vector<bfloat16> v(static_cast<std::size_t>(R) * kDim, bfloat16(0.0F));
    for (std::size_t i = 0; i < x.size(); ++i) {
        v[i] = std::bit_cast<bfloat16>(float_to_bf16(x[i]));
    }
    return ttnn::Tensor::from_vector(v, row_spec(ttnn::DataType::BFLOAT16, R), &dense::device());
}

ttnn::Tensor device_out(int R) {
    return ttnn::Tensor::from_vector(
        std::vector<float>(static_cast<std::size_t>(R) * kDim, 7.0F),
        row_spec(ttnn::DataType::FLOAT32, R),
        &dense::device());
}

std::vector<float> to_host(const ttnn::Tensor& t) { return t.to_vector<float>(); }

std::vector<Pick> emulation_picks(std::span<const HotPick> picks, std::span<const Expert> experts) {
    std::vector<Pick> out;
    for (const HotPick& p : picks) {
        out.push_back({p.row, p.expert, p.weight, &experts[static_cast<std::size_t>(p.slot)]});
    }
    return out;
}

Compared compare(std::span<const float> got, std::span<const float> want) {
    if (got.size() != want.size() || got.empty()) {
        throw std::invalid_argument("compare: sizes differ");
    }
    double ma = 0, mb = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        ma += got[i];
        mb += want[i];
    }
    ma /= static_cast<double>(got.size());
    mb /= static_cast<double>(got.size());
    double ab = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        ab += (got[i] - ma) * (want[i] - mb);
        aa += (got[i] - ma) * (got[i] - ma);
        bb += (want[i] - mb) * (want[i] - mb);
    }
    return {ab / std::sqrt(aa * bb), rel_l2(got, want)};
}

double rel_l2(std::span<const float> got, std::span<const float> want) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - want[i];
        num += d * d;
        den += static_cast<double>(want[i]) * want[i];
    }
    return std::sqrt(num / den);
}

}  // namespace ttiom::test::devexp
