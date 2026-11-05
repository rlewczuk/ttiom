// SPDX-License-Identifier: Apache-2.0

// The host fp32 emulation of the Hot Experts' FFN (002-ENGINE/DEVEXP § Emulation): the steps of the checkpoint's
// Expert.forward and linear() (model.py 843-853, 181-207) on weights unpacked from slot pages, as the device runs
// them. MOE's tests reuse it.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "ttiom/loader/device_pack.hpp"

namespace ttiom::test::devexp {

inline constexpr int kDim = 5120;    // model dim: K of gate and up, N of down
inline constexpr int kInter = 2304;  // moe_inter_dim
inline constexpr float kSwigluLimit = 10.0F;

// W [rows, cols] in fp32, row-major, read with its rows rotated: row(n) is stored row (n + shift) % rows. The
// rotation lets the synthetic tests build distinct experts from one packing (pages rotated by whole tile rows).
struct Matrix {
    std::shared_ptr<const std::vector<float>> data;
    int rows = 0;
    int cols = 0;
    int shift = 0;

    const float* row(int n) const {
        return data->data() + static_cast<std::size_t>((n + shift) % rows) * static_cast<std::size_t>(cols);
    }
    Matrix shifted(int by) const { return {data, rows, cols, (shift + by) % rows}; }
};

// unpack and pack call tt-metal's BFP packers, which create tt-metal's MetalContext and open the cluster: a `host`
// test that uses them sets TT_METAL_MOCK_CLUSTER_DESC_PATH, as host_devexp does (test/devexp/CMakeLists.txt).

// The matrix W [rows, cols] of its tile pages as a slot stores them: 32 x 32 tiles row by row of tiles, each
// in bfp8_b or bfp4_b, unpacked with tt-metal's unpack_bfp{8,4}_tiles_into_float_vec.
Matrix unpack(std::span<const std::byte> pages, TensixFormat format, int rows, int cols);
// The inverse: W [rows, cols] row-major packed into those pages with pack_as_bfp{8,4}_tiles.
std::vector<std::byte> pack(std::span<const float> w, TensixFormat format, int rows, int cols);

// Rounds row-major W [rows, cols] in place to FP4 values as the Device Variants hold them: per 16 consecutive
// columns (one face row, along K in nk), scale s = 2^ceil(log2(amax / 6)), w = s * E2M1(w / s), E2M1 to nearest
// with ties to even. bfp8_b holds the result exactly, and LoFi forms its products with FP8-grid x exactly.
void round_fp4_per16(std::span<float> w);

// One Routed Expert as its slot holds it: W1 and W3 [inter, dim], W2 [dim, inter] (nk); the real experts
// are [kInter, kDim] and [kDim, kInter].
struct Expert {
    Matrix gate, up, down;
};

struct Pick {
    int row;       // into x
    int expert;    // the expert id; row sums add in ascending id
    float weight;  // the gate weight
    const Expert* ffn;
};

// Per pick: weight * FFN(x[row]) in fp32, [picks.size(), dim] row-major. x [rows, dim] holds the FP8-rounded
// MoE input (not rounded again). gate and up are rounded to bf16 as fp4_gemm returns them; h = silu(min(gate,
// 10)) * clamp(up, -10, 10) and weight * h in fp32; then bf16 and act_quant_fp8; then the down GEMM accumulated in
// fp32. GEMMs accumulate in fp32 in a fixed order; the work runs on up to 16 threads. The experts' shapes give
// the intermediate size (the real ones: dim kDim, kInter).
std::vector<float> pick_outputs(std::span<const float> x, std::span<const Pick> picks, int dim = kDim);

// Per row of x: the fp32 sum of its picks' outputs in ascending expert id from +0, [rows, kDim]; 0 for a row
// without picks.
std::vector<float> row_sums(int rows, std::span<const Pick> picks, std::span<const float> outputs, int dim = kDim);

}  // namespace ttiom::test::devexp
