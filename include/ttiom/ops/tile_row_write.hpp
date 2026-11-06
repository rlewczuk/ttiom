// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/ops/row_write.hpp"  // skip_row

namespace ttiom::ops {

// For each r < R with rows[r] < T (so skip_row skips): dst row rows[r] = src row r, packed into dst's TILE format.
// Every other value and byte of dst is unchanged. Enqueued on CQ0; allocates nothing; traceable (only buffer
// addresses differ between calls of one shape).
//
// src [1, 1, R, W]: BFLOAT16, ROW_MAJOR, interleaved, in DRAM or L1, a row a multiple of the DRAM alignment in bytes.
// dst [1, 1, T, W]: TILE, BFLOAT16 or BFLOAT8_B, interleaved, in DRAM; T and W multiples of 32. rows [R]: UINT32,
// ROW_MAJOR, interleaved, in DRAM or L1. The targets of written rows must be distinct; a dst row written twice has
// unspecified content.
//
// BFLOAT16: a byte copy. BFLOAT8_B: each 16-value face row of a written row gets its own shared exponent and
// mantissas by tt-metal's host packer's rule (convert_u32_to_bfp<Bfp8_b, false>): the shared exponent is the face
// row's largest exponent; zero and denormals pack to 0; each mantissa, with its hidden bit, is shifted down by its
// distance to the shared exponent and rounded to 7 bits, to nearest, ties to even, saturating at 127; the sign is
// cleared on a zero mantissa. Exact on values that are exact in bfp8_b (e.g. FP4 values with E8M0 per-32 scales).
//
// W / 32 tiles of dst, one src row and all of `rows` must fit the op's 512 KiB per-core L1 scratch; a larger call
// throws.
void write_tile_rows(const ttnn::Tensor& src, const ttnn::Tensor& rows, const ttnn::Tensor& dst);

}  // namespace ttiom::ops
