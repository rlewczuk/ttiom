// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

#include "dense/layer_table.hpp"

// The block-level steps of an index source (INDEXER spec § Computation; model.py 557-611), on one block of B query
// rows against T key columns (T a multiple of 32): the scores, layer 20's candidate blocks and the candidate mask of
// the later index sources (ttiom::ops' index candidate ops, OP-INDEX-CANDIDATES), and the top-512. Each call allocates
// only transients.
namespace ttiom::dense::attn {

inline constexpr std::uint32_t kCandidateTopBlocks = 2048;  // candidate_topk_blocks
inline constexpr std::uint32_t kIndexTopk = 512;            // index_topk

// The scores of one block (model.py 557-559): q [1,32,B,128] and k [1,1,T,128] bfp8_b TILE (k's last 32 rows zero, so
// the op's own causal mask, given chunk_start_idx T - 32, masks none of the others), weights [1,1,B,32] bf16 TILE with
// the 1/64 scale folded in. indexer_score_dsa with the bf16 DEST it requires (ARCH § 3.9's exception), at HiFi2:
// against fp64 at 131,104 keys LoFi missed by 2.3e-2 rel. L2 (it truncates the bf16 weights), HiFi2 7.5e-3, HiFi4
// 8.5e-3 (dense_indexer_full). kv_len [1,1] u32 (the step's valid_len) and row_kv_len [B] u32 (the rows' visible
// counts), both ROW_MAJOR in DRAM and read on the device, so a replay follows them: [1,1,B,T] bf16 ROW_MAJOR, only the
// columns below min(ceil32(kv_len), T) written (the rest hold stale bytes; work scales with that prefix), -inf at
// t >= row_kv_len[s] among them. With kv_start ([1,1] u32, as kv_len; rows of several Sessions: the lowest active
// region's start) only the columns [floor32(kv_start), ceil32(kv_len)) are written, and work scales with that span.
ttnn::Tensor score_block(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    const ttnn::Tensor& kv_len,
    const ttnn::Tensor& row_kv_len,
    const ttnn::Tensor* kv_start = nullptr);

// The top-512 (model.py 578-581): scores [1,1,B,T] bf16 (any layout), valid_len [1,1] u32 ROW_MAJOR (columns from it on
// are not read). [1,1,B,512] u32 ROW_MAJOR in score order, -inf picks and missing ones kSentinel. With ranges ([B, 2]
// u32, a row's (start, length)) each row searches its own range instead, its ids absolute; valid_len is unused.
ttnn::Tensor top512(const ttnn::Tensor& scores, const ttnn::Tensor& valid_len, const ttnn::Tensor* ranges = nullptr);

// What one index source's block needs beyond its scores, by its layer's Candidates kind: computes reads pin (the whole
// [R] u32 ROW_MAJOR candidate_pin) and writes candidates; applies reads candidates; candidates [1,1,R,2048] u32
// ROW_MAJOR, the whole step's. Rows of several Sessions (StageEnv::per_row) also set ranges (the [R, 2] ranges of the
// source's ratio), block_ranges (block_ranges1), kv_start (the ratio's kv_start) and region (the group's stride):
// each op then takes its range form, and the scorer starts at kv_start.
struct IndexBlock {
    Candidates kind = Candidates::none;
    const ttnn::Tensor* pin = nullptr;
    ttnn::Tensor* candidates = nullptr;
    const ttnn::Tensor *ranges = nullptr, *block_ranges = nullptr, *kv_start = nullptr;
    std::uint32_t region = 0;
};

// The query rows first .. first+B of an index source (model.py 557-581): score_block(q8, k, weights, valid_len,
// visible, block.kv_start), q8 and weights the block's rows, visible their [B] visible counts. At computes the block
// maxima of those rows (candidate_block_maxima, over the columns below ceil32(valid_len)) and their top 2,048 into
// those rows of *candidates; at applies their candidate mask in place (mask_candidate_blocks); then the top-512 into
// those rows of picks [1,1,R,512]. The op's row_kv_len is the causal mask, and nothing reads a column past valid_len.
// Returns the scores the top-512 read, [1,1,B,T] bf16 ROW_MAJOR, the columns from ceil32(valid_len) on (and with
// kv_start those below floor32(kv_start)) stale; no op reads them: each row's range starts at or past kv_start.
ttnn::Tensor index_block(
    const ttnn::Tensor& q8,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    const ttnn::Tensor& valid_len,
    const ttnn::Tensor& visible,
    const IndexBlock& block,
    std::uint32_t first,
    ttnn::Tensor& picks);

}  // namespace ttiom::dense::attn
