// SPDX-License-Identifier: Apache-2.0

#include "dense/hc.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor/mesh_tensor.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/stages/compute_config.hpp"

namespace ttiom::dense::hc {

namespace {

constexpr int kN = 4;  // hc_mult

// fp32 → bf16 bits, round to nearest even; NaN stays a quiet NaN.
std::uint16_t to_bf16(float v) {
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    if (std::isnan(v)) {
        return static_cast<std::uint16_t>((b >> 16) | 0x40U);
    }
    return static_cast<std::uint16_t>((b + 0x7FFFU + ((b >> 16) & 1U)) >> 16);
}

float from_bf16(std::uint16_t h) { return std::bit_cast<float>(std::uint32_t{h} << 16); }

}  // namespace

void split_bf16(std::span<const float> v, std::span<std::uint16_t> hi, std::span<std::uint16_t> lo) {
    if (hi.size() != v.size() || lo.size() != v.size()) {
        throw std::invalid_argument("split_bf16: hi and lo must have v's size");
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        hi[i] = to_bf16(v[i]);
        lo[i] = to_bf16(v[i] - from_bf16(hi[i]));
    }
}

std::vector<float> to_columns(std::span<const float> v, int n) {
    const auto un = static_cast<std::size_t>(n);
    if (n <= 0 || v.size() % un != 0) {
        throw std::invalid_argument("to_columns: size is not a multiple of n");
    }
    std::vector<float> wide(v.size() * kColumnPitch, 0.0f);
    for (std::size_t i = 0; i < v.size(); ++i) {
        wide[i * kColumnPitch] = v[i];  // row r, column c: (r·n + c)·32 = r·32n + 32c
    }
    return wide;
}

std::vector<float> from_columns(std::span<const float> v, int n) {
    const auto un = static_cast<std::size_t>(n);
    if (n <= 0 || v.size() % (un * kColumnPitch) != 0) {
        throw std::invalid_argument("from_columns: size is not a multiple of 32n");
    }
    std::vector<float> mix(v.size() / kColumnPitch);
    for (std::size_t i = 0; i < mix.size(); ++i) {
        mix[i] = v[i * kColumnPitch];
    }
    return mix;
}

std::pair<ttnn::Tensor, ttnn::Tensor> halves_view(const ttnn::Tensor& fp32) {
    if (fp32.dtype() != ttnn::DataType::FLOAT32 || fp32.layout() != ttnn::Layout::TILE ||
        fp32.memory_config() != tt::tt_metal::MemoryConfig{}) {
        throw std::invalid_argument("halves_view: not an fp32 TILE DRAM-interleaved tensor");
    }
    const tt::tt_metal::TensorSpec spec(
        fp32.logical_shape(),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    const auto& buffer = fp32.device_storage().get_mesh_buffer();
    ttnn::MeshDevice& device = *buffer.device();
    const std::uint64_t page = spec.compute_page_size_bytes();
    const std::uint64_t pages = spec.compute_packed_buffer_size_bytes() / page;
    const std::uint64_t banks = device.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    if (2 * page != fp32.tensor_spec().compute_page_size_bytes() ||
        pages != fp32.tensor_spec().compute_packed_buffer_size_bytes() / (2 * page)) {
        throw std::invalid_argument("halves_view: page sizes or counts differ");
    }
    auto local = buffer.device_local_config();
    local.page_size = page;
    const tt::tt_metal::distributed::ReplicatedBufferConfig global{.size = pages * page};
    const auto view = [&](std::uint64_t offset) {
        auto mesh_buffer =
            tt::tt_metal::distributed::MeshBuffer::create(global, local, &device, buffer.address() + offset);
        return ttnn::Tensor(tt::tt_metal::MeshTensor::from_buffer(std::move(*mesh_buffer), spec));
    };
    return {view(0), view(((pages + banks - 1) / banks) * page)};
}

ttnn::Tensor page_view(const ttnn::Tensor& t, const ttnn::Shape& shape, std::uint64_t first_page) {
    if (t.layout() != ttnn::Layout::TILE || t.memory_config() != tt::tt_metal::MemoryConfig{} || shape.rank() != 4) {
        throw std::invalid_argument("page_view: not a TILE DRAM-interleaved tensor, or not a 4-D shape");
    }
    const tt::tt_metal::TensorSpec spec(
        shape,
        tt::tt_metal::TensorLayout(
            t.dtype(), tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    const auto& buffer = t.device_storage().get_mesh_buffer();
    const std::uint64_t page = t.tensor_spec().compute_page_size_bytes();
    const std::uint64_t pages = t.tensor_spec().compute_packed_buffer_size_bytes() / page;
    const std::uint64_t n = spec.compute_packed_buffer_size_bytes() / page;
    const std::uint64_t banks = buffer.device()->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    if (spec.compute_page_size_bytes() != page || first_page % banks != 0 || first_page + n > pages) {
        throw std::invalid_argument(
            "page_view: the shape's page size differs, or its pages [" + std::to_string(first_page) + ", " +
            std::to_string(first_page + n) + ") are not within the " + std::to_string(pages) +
            " pages from a bank-aligned start");
    }
    // An interleaved buffer's page i lies at (i / banks) · page in bank i mod banks.
    const tt::tt_metal::distributed::ReplicatedBufferConfig global{.size = n * page};
    auto view = tt::tt_metal::distributed::MeshBuffer::create(
        global, buffer.device_local_config(), buffer.device(), buffer.address() + ((first_page / banks) * page));
    return ttnn::Tensor(tt::tt_metal::MeshTensor::from_buffer(std::move(*view), spec));
}

ttnn::Tensor row_sum(const ttnn::Tensor& x) {
    constexpr std::uint32_t kChunk = 1024;  // the view's chunk width: 32 tiles of a tile row
    const auto& shape = x.logical_shape();
    const std::uint32_t R = shape[-2];
    const std::uint32_t W = shape[-1];
    if (W % kChunk != 0 || W <= kChunk || R % 32 != 0 || x.layout() != ttnn::Layout::TILE ||
        x.memory_config() != tt::tt_metal::MemoryConfig{}) {
        return ttnn::sum(x, -1, true);
    }
    // A [1,1,R,W] TILE tensor's pages are tile-row-major, so chunk k of tile row r is element [r, k] of the view:
    // W/1024 row sums of 1024 in parallel, then their sum in chunk order.
    const ttnn::Tensor view = page_view(x, ttnn::Shape({R / 32, W / kChunk, 32, kChunk}));
    const ttnn::Tensor chunks = ttnn::sum(view, -1, true);  // [R/32, W/1024, 32, 1]
    // [R/32, 1, 32, 1] → [1, 1, R, 1]: the same pages, so ttnn::reshape returns a view that owns them.
    return ttnn::reshape(ttnn::sum(chunks, 1, true), ttnn::Shape({1, 1, R, 1}));
}

void split(const ttnn::Tensor& x, const ttnn::Tensor& hi, const ttnn::Tensor& lo) {
    ttnn::typecast(x, ttnn::DataType::BFLOAT16, std::nullopt, hi);
    // x − hi with both operands fp32: with hi's bf16 tensor as the second operand, the subtract reads x at TF32
    // precision (measured on the p150a: lo wrong in 24,458 of 24,576 values).
    ttnn::subtract(x, ttnn::typecast(hi, ttnn::DataType::FLOAT32), ttnn::DataType::BFLOAT16, std::nullopt, lo);
}

ttnn::Tensor column(const ttnn::Tensor& mix, std::uint32_t c) {
    const auto R = mix.logical_shape()[-2];
    if (mix.logical_shape()[-1] % kColumnPitch != 0) {
        throw std::invalid_argument("hc::column: the mix's width is not a multiple of the column pitch");
    }
    const std::uint32_t e = c * kColumnPitch;
    return ttnn::slice(
        mix,
        ttsl::SmallVector<std::uint32_t>{0, 0, 0, e},
        ttsl::SmallVector<std::uint32_t>{1, 1, R, e + 1},
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

namespace {

ttnn::Tensor stream(const ttnn::Tensor& streams, std::uint32_t s) {
    const auto R = streams.logical_shape()[-2];
    const auto W = streams.logical_shape()[-1] / kN;
    return ttnn::slice(
        streams,
        ttsl::SmallVector<std::uint32_t>{0, 0, 0, s * W},
        ttsl::SmallVector<std::uint32_t>{1, 1, R, (s + 1) * W},
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

}  // namespace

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
    // Each output stream is a transient; concat takes no output tensor, and slice_write writes row-major pages only.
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

ttnn::Tensor rms_scale(const ttnn::Tensor& x, float eps) {
    const auto width = static_cast<float>(x.logical_shape()[-1]);
    const ttnn::Tensor ss = row_sum(ttnn::multiply(x, x));
    ttnn::multiply(ss, 1.0f / width, std::nullopt, std::nullopt, ss);
    ttnn::add(ss, eps, std::nullopt, std::nullopt, ss);
    ttnn::rsqrt(ss, false, std::nullopt, ss);
    return ss;
}

void mixes(
    const ttnn::Tensor& streams,
    const MixWeights& w,
    const MixScratch& scratch,
    float norm_eps,
    const ttnn::Tensor& pre,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb) {
    split(streams, scratch.x_hi, scratch.x_lo);
    const auto project = [](const ttnn::Tensor& a, const ttnn::Tensor& b, const std::optional<ttnn::Tensor>& out) {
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
            matmul_config(tt::tt_metal::MathFidelity::HiFi4),
            std::nullopt,
            std::nullopt,
            out);
    };
    const ttnn::Tensor& m = scratch.mixes;
    project(scratch.x_hi, w.fn_hi, m);
    ttnn::add(m, project(scratch.x_hi, w.fn_lo, std::nullopt), std::nullopt, std::nullopt, m);
    ttnn::add(m, project(scratch.x_lo, w.fn_hi, std::nullopt), std::nullopt, std::nullopt, m);
    ttnn::multiply(m, rms_scale(streams, norm_eps), std::nullopt, std::nullopt, m);
    ops::split_sinkhorn(m, w.sinkhorn, pre, post, comb);
}

}  // namespace ttiom::dense::hc
