// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/row_write.hpp"

namespace ttiom::ops {

inline constexpr std::uint32_t index_list_window = 128;  // window entries of a list row
inline constexpr std::uint32_t index_list_picks = 512;   // compressed entries of a list row
inline constexpr std::uint32_t index_list_width = index_list_window + index_list_picks;  // 640

// A layer's sparse_sdpa index list (docs/architecture.md § 3.3 KV groups) in one dataflow-only program. For every
// row r and column j < 640, with e = perm[r, j]:
//   list[r, j] = slots[r, e] + ring_base               (e < 128; u32, wrapping)
//              = picks[r, e - 128] + compressed_base   (128 <= e < 640, picks given; u32, wrapping)
//              = skip_row (0xFFFF'FFFF)                (otherwise: e >= 640, or 128 <= e < 640 without picks)
// Enqueued on CQ0; allocates nothing. ring_base, compressed_base and the buffer addresses are runtime arguments:
// calls that differ only in them share one program (one with picks, one without), so a program-cache hit and a
// trace replay work.
//
// | Tensor | Shape                    | Dtype  | Layout    | Memory                  |
// |--------|--------------------------|--------|-----------|-------------------------|
// | slots  | [1, 1, R, 128]           | UINT32 | ROW_MAJOR | interleaved, DRAM or L1 |
// | picks  | [1, 1, R, 512], or null  | UINT32 | ROW_MAJOR | interleaved, DRAM or L1 |
// | perm   | [1, 1, R, 640]           | UINT32 | ROW_MAJOR | interleaved, DRAM or L1 |
// | list   | [1, 1, R, 640], prealloc | UINT32 | ROW_MAJOR | interleaved, DRAM or L1 |
//
// R >= 1; the tensors are on one device and list is none of the inputs' buffers. std::invalid_argument, naming the
// tensor, for any other shape, dtype, layout, memory or aliasing.
void index_list(
    const ttnn::Tensor& slots,
    std::uint32_t ring_base,
    const ttnn::Tensor* picks,
    std::uint32_t compressed_base,
    const ttnn::Tensor& perm,
    const ttnn::Tensor& list);

}  // namespace ttiom::ops
