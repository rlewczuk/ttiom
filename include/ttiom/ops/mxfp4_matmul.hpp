// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

enum class Mxfp4Mode : std::uint8_t { scan, grouped };

// Fused Coded Form decode and matmul: out = x · Wᵀ per slot (scan) or per group (grouped), W read from a Coded
// Form slot tensor as stored (docs/formats.md § Coded Pack, Page layout). LoFi, fp32 Dest; K reduced in ascending
// K-tile order with exact fp32 partials between K blocks. Enqueued on CQ0; allocates nothing; the mask and index
// values are read on the device, so one program and one trace serve any picks.
//
// clang-format off
// | Tensor          | Shape                                         | Dtype              | Layout    | Memory            |
// |-----------------|-----------------------------------------------|--------------------|-----------|-------------------|
// | x (scan)        | [1, 1, 32, K] (shared) or [1, S, 32, K]       | BFLOAT16           | TILE      | DRAM interleaved  |
// | x (grouped)     | [1, n, Mg, K], Mg ∈ {32, 64, 128}             | BFLOAT16           | TILE      | DRAM interleaved  |
// | w               | [1, S, N·K / 2048, 272]                       | UINT32             | ROW_MAJOR | DRAM interleaved  |
// | select (scan)   | [1, 1, 1, S]: 1.0 active, 0.0 inactive        | BFLOAT16           | ROW_MAJOR | DRAM interleaved  |
// | select (grouped)| [1, 1, 1, n]: the slot of each group          | UINT16             | ROW_MAJOR | DRAM interleaved  |
// | out (scan)      | [1, S, 32, N], preallocated                   | BFLOAT16 / FLOAT32 | TILE      | DRAM interleaved  |
// | out (grouped)   | [1, n, Mg, N], preallocated                   | BFLOAT16 / FLOAT32 | TILE      | DRAM interleaved  |
// clang-format on
//
// - K % 64 == 0 and N % 32 == 0 (both > 0), S >= 1, n >= 1; the tensors are on one device, and out is none of the
//   inputs' buffers. The x, w, select and out tiles of a call fit the cores' L1 (any N and K of the model do).
// - The output dtype is out's. Scan: each active slot s gives x · W_sᵀ from the shared x or from x's row block s,
//   into out's slot s; inactive slots' places are +0 on every call, eager and replayed. Slot s is active iff its
//   mask value is nonzero, ignoring the sign (bits & 0x7FFF; -0 is inactive). Grouped: group g gives
//   x_g · W_sᵀ for s = select[g], all n groups computed, repeated indices included.
// - Scan and grouped mode give the same bits for the same x row and slot.
// - Not checked: mask values other than ±0 and 1.0 (any other nonzero value is active) and indices >= S, which read
//   pages outside slot range.
// - The compute config is fixed: LoFi, fp32_dest_acc_en, math_approx_mode false. The program-cache key is the mode
//   and the shapes and out's dtype, never the mask or index values or the buffer addresses.
// - std::invalid_argument, naming the tensor, for any other dtype, layout, memory, shape, device or aliasing,
//   thrown before anything is enqueued.
void mxfp4_matmul(
    Mxfp4Mode mode, const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::Tensor& select, const ttnn::Tensor& out);

}  // namespace ttiom::ops
