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
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "ttiom/ops/hc_mixes.hpp"
#include "ttiom/ops/hc_post.hpp"
#include "ttiom/ops/hc_pre.hpp"

namespace ttiom::dense::hc {

namespace {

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

ttnn::Tensor page_view(
    const ttnn::Tensor& t,
    const ttnn::Shape& shape,
    std::uint64_t first_page,
    ttnn::Layout layout,
    std::optional<ttnn::DataType> dtype) {
    const tt::tt_metal::MemoryConfig& mc = t.memory_config();
    if ((mc != tt::tt_metal::MemoryConfig{} && mc != ttnn::L1_MEMORY_CONFIG) || shape.rank() != 4) {
        throw std::invalid_argument("page_view: not a DRAM- or L1-interleaved tensor, or not a 4-D shape");
    }
    const tt::tt_metal::TensorSpec spec(
        shape, tt::tt_metal::TensorLayout(dtype.value_or(t.dtype()), tt::tt_metal::PageConfig(layout), mc));
    const auto& buffer = t.device_storage().get_mesh_buffer();
    const std::uint64_t page = t.tensor_spec().compute_page_size_bytes();
    const std::uint64_t pages = t.tensor_spec().compute_packed_buffer_size_bytes() / page;
    const std::uint64_t n = spec.compute_packed_buffer_size_bytes() / page;
    const std::uint64_t banks = buffer.device()->allocator()->get_num_banks(mc.buffer_type());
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

ttnn::Tensor rms_scale(const ttnn::Tensor& x, float eps) {
    const auto width = static_cast<float>(x.logical_shape()[-1]);
    const ttnn::Tensor ss = row_sum(ttnn::multiply(x, x));
    ttnn::multiply(ss, 1.0f / width, std::nullopt, std::nullopt, ss);
    ttnn::add(ss, eps, std::nullopt, std::nullopt, ss);
    ttnn::rsqrt(ss, false, std::nullopt, ss);
    return ss;
}

void pre(const ttnn::Tensor& streams, const ttnn::Tensor& mix, const ttnn::Tensor& out) {
    ops::hc_pre(streams, mix, out);
}

void post(
    const ttnn::Tensor& x,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& out) {
    ops::hc_post(x, residual, post, comb, out);
}

void mixes(
    const ttnn::Tensor& streams,
    const MixWeights& w,
    float norm_eps,
    const ttnn::Tensor& projection,
    const ttnn::Tensor& pre,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb) {
    ops::hc_mixes(streams, w.fn_hi, w.fn_lo, norm_eps, projection);
    ops::split_sinkhorn(projection, w.sinkhorn, pre, post, comb);
}

}  // namespace ttiom::dense::hc
