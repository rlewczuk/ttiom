// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

namespace ttiom::ops {

inline constexpr std::uint32_t skip_row = 0xFFFF'FFFF;

// For each r < R with rows[r] != skip_row and rows[r] + row_offset < T:
// dst row (rows[r] + row_offset) = src row r, byte for byte.
// Every other row of dst is unchanged. Enqueued on CQ0; allocates nothing.
//
// src [1, 1, R, W] and dst [1, 1, T, W]: the same ROW_MAJOR dtype, interleaved, src in DRAM or L1, dst in
// DRAM, a row of W elements a multiple of the DRAM alignment in bytes. rows [R]: UINT32, ROW_MAJOR,
// interleaved in DRAM or L1. src and dst are different buffers. The targets of written rows must be distinct;
// a dst row written twice has unspecified content. row_offset is a runtime argument: calls that differ only
// in it share one program, and a trace replays the captured value.
// A core (R split over the compute grid) keeps its share of rows and 8 rows of src in flight in the op's 512 KiB
// per-core L1 scratch. A row over that slot budget (about 64 KiB) is copied in aligned pieces of it, so only the
// row ids must fit: up to about 130,000 a core, a larger call throws.
void write_rows(const ttnn::Tensor& src, const ttnn::Tensor& rows, const ttnn::Tensor& dst, std::uint32_t row_offset);

}  // namespace ttiom::ops
