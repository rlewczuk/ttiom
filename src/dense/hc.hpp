// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/sinkhorn.hpp"

// DeepSeek-V4.1's hyper-connections (model.py 950-968, kernel.py 406-474; HC spec § Interfaces): the four fp32
// streams packed as [1,1,R,4·5120], stream s in columns s·5120 ..; mixes per row pre [4], post [4] and comb [16],
// comb column 4i+j = comb[i][j], i the input stream and j the output stream, each mix column c on the device at
// element column kColumnPitch·c (split_sinkhorn's layout). Outputs are preallocated; the device functions enqueue
// work on CQ0 only, and what they allocate is freed before they return.
namespace ttiom::dense::hc {

inline constexpr int kMixes = 24;  // (2 + 4) · 4

// The mixes' column pitch on the device: column c is column 0 of tile c of its tile row, the other elements 0, so
// each column is a tile-aligned slice. pre and post are [1,1,R,128], comb [1,1,R,512].
inline constexpr int kColumnPitch = 32;

// Host: [rows × n] → [rows × 32n] at the column pitch, zeros elsewhere; throws std::invalid_argument unless n > 0
// and v's size is a multiple of n.
std::vector<float> to_columns(std::span<const float> v, int n);

// Host: [rows × 32n] → [rows × n], element column 32c of each row; throws std::invalid_argument unless n > 0 and
// v's size is a multiple of 32n.
std::vector<float> from_columns(std::span<const float> v, int n);

// Host: hi = bf16(v) and lo = bf16(v − hi), each rounded to nearest even, as bf16 bit patterns; v − hi is exact in
// fp32, so hi + lo carries 16 of v's 24 significand bits and lo's rounding the rest.
void split_bf16(std::span<const float> v, std::span<std::uint16_t> hi, std::span<std::uint16_t> lo);

// hi = bf16(x), lo = bf16(x − hi) on the device, fp32-exact (SFPU): x [1,1,R,W] fp32 TILE, hi and lo bf16 TILE of
// x's shape.
void split(const ttnn::Tensor& x, const ttnn::Tensor& hi, const ttnn::Tensor& lo);

// Two bf16 [1,1,R,W] TILE views on the bytes of an fp32 [1,1,R,W] TILE DRAM tensor (docs/architecture.md § 4.4):
// both have its page count at half the page size, so in each bank the first view takes the first half of the fp32
// tensor's share and the second view the rest. Non-owning: `fp32` must outlive them.
std::pair<ttnn::Tensor, ttnn::Tensor> halves_view(const ttnn::Tensor& fp32);

// Mix column c, [1,1,R,1] fp32 TILE: the tile-aligned slice of element columns [32c, 32c + 1), one program.
// std::invalid_argument unless mix's width is a multiple of kColumnPitch.
ttnn::Tensor column(const ttnn::Tensor& mix, std::uint32_t c);

// out [1,1,R,5120] fp32 = Σ_s mix[:, s] · stream s, for s = 0..3 in that order; mix [1,1,R,128] fp32.
void pre(const ttnn::Tensor& streams, const ttnn::Tensor& mix, const ttnn::Tensor& out);

// out stream j = post[:, j] · x + Σ_i comb[:, 4i+j] · residual stream i, in fp32; x [1,1,R,5120] bf16 or fp32,
// residual and out [1,1,R,4·5120] fp32, distinct; post [1,1,R,128] and comb [1,1,R,512] fp32.
void post(
    const ttnn::Tensor& x,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& out);

// A non-owning view of a DRAM-interleaved tensor's pages [first_page, first_page + n), in order, with another 4-D
// shape of t's dtype and page size in `layout` whose n pages fit; first_page a multiple of the DRAM bank count (the
// view's page 0 must sit in bank 0). std::invalid_argument otherwise. `t` must outlive it. A bf16 TILE page and a
// ROW_MAJOR row of 1,024 bf16 are both 2,048 B, so a bf16 TILE [1,H,R,D] is the ROW_MAJOR [1, H·R/32, D/32, 1024]
// whose row (g, c) is tile column c of tile row g (attn::rope's view).
ttnn::Tensor page_view(
    const ttnn::Tensor& t,
    const ttnn::Shape& shape,
    std::uint64_t first_page = 0,
    ttnn::Layout layout = ttnn::Layout::TILE);

// Σ over the last dimension, [1,1,R,1] fp32: x [1,1,R,W] fp32 TILE. For W a multiple of 1024 above 1024, R a
// multiple of 32 and x in DRAM (interleaved), the sums of the 1024-wide chunks of page_view [R/32, W/1024, 32, 1024],
// then their sum in chunk order; otherwise ttnn::sum(x, -1). A fixed order either way.
ttnn::Tensor row_sum(const ttnn::Tensor& x);

// rsqrt(mean(x²) + eps) per row, [1,1,R,1] fp32: x [1,1,R,W] fp32 TILE, x² and row_sum on the SFPU in fp32
// (ttnn::sum's default for fp32). The statistic of mixes and of the block norms.
ttnn::Tensor rms_scale(const ttnn::Tensor& x, float eps);

// One sublayer's mix weights: hc_*_fn split into bf16 halves, [20480, 24] TILE (kn), and its Sinkhorn split's
// parameters (hc_*_scale, hc_*_base, hc_sinkhorn_iters, hc_eps).
struct MixWeights {
    const ttnn::Tensor& fn_hi;
    const ttnn::Tensor& fn_lo;
    const ops::SinkhornParams& sinkhorn;
};

// mixes' scratch: x's halves, bf16 [1,1,R,20480] TILE, and the [1,1,R,24] fp32 TILE projection.
struct MixScratch {
    const ttnn::Tensor& x_hi;
    const ttnn::Tensor& x_lo;
    const ttnn::Tensor& mixes;
};

// Block.hc_mixes: mixes = (x · fn) · rsqrt(mean(x²) + norm_eps) over the row's 20,480 fp32 values, the projection
// as x_hi·fn_hi + x_hi·fn_lo + x_lo·fn_hi (docs/architecture.md § 3.9); then ttiom::ops::split_sinkhorn into pre,
// post, comb.
void mixes(
    const ttnn::Tensor& streams,
    const MixWeights&,
    const MixScratch&,
    float norm_eps,
    const ttnn::Tensor& pre,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb);

}  // namespace ttiom::dense::hc
