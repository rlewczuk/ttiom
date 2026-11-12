// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

// The indexer's candidate chain (model.py 571-611) over the valid columns of the scores only: layer 20's block maxima
// for its top-2,048 candidate blocks, and the candidate mask of the later index sources. Both read the scores as
// indexer_score_dsa writes them, [1,1,B,T] bf16 ROW_MAJOR interleaved in DRAM (T a multiple of 32), and valid_len,
// [1,1] u32 ROW_MAJOR in DRAM, on the device, so a trace replay follows the step's value. With
// P = min(ceil32(valid_len), T) they read only the columns below P, so their reads scale with the prefix. Raw bf16
// bits, compared as integers on the data-movement cores; enqueued on CQ0. row_offset is a runtime argument: calls
// that differ only in it share one program, and a trace replays the captured value.
namespace ttiom::ops {

// The block maxima of layer 20 (model.py 597-604), as the input of topk_large_indices(maxima, 2048). pin [R] u32
// ROW_MAJOR (candidate_pin), rows row_offset .. row_offset+B of it. Returns [1,1,B,nbp] bf16 ROW_MAJOR,
// nbp = max(2048, ceil32(T/8)): block j < P/8 of row r the maximum of columns 8j .. 8j+7 (-0 and denormals read as
// +0, as ttnn::maximum reads them), -inf from P/8 on, +inf at j == pin[row_offset + r]. Every block is written:
// topk_large_indices orders tied values by the width it searches, so a top-k over the blocks below ceil(valid_len/8)
// alone ranks ties differently from one over all nbp. Reads scale with P, the -inf writes (2 bytes a block) with nbp.
ttnn::Tensor candidate_block_maxima(
    const ttnn::Tensor& scores, const ttnn::Tensor& valid_len, const ttnn::Tensor& pin, std::uint32_t row_offset);

// The candidate mask of index sources 24-36 (model.py 573-575), in place: column t < P of row r becomes -inf unless
// block t div 8 is among candidates[row_offset + r, 0 .. 2047] ([1,1,R,2048] u32 ROW_MAJOR; ids >= T/8, kSentinel
// among them, keep nothing); a kept value stays as ttnn::add(x, 0) leaves it. Columns from P on are unchanged.
void mask_candidate_blocks(
    const ttnn::Tensor& scores,
    const ttnn::Tensor& valid_len,
    const ttnn::Tensor& candidates,
    std::uint32_t row_offset);

}  // namespace ttiom::ops
