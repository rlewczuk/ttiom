// SPDX-License-Identifier: Apache-2.0

#include "dense/stages/attention/candidates.hpp"

#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include "ttnn_compat/indexer_ops.hpp"

#include "ttiom/ops/index_candidates.hpp"

namespace ttiom::dense::attn {

namespace {

const ttsl::SmallVector<std::uint32_t> kStep{1, 1, 1, 1};

ttnn::Tensor rm(const ttnn::Tensor& t) { return ttnn::to_layout(t, ttnn::Layout::ROW_MAJOR); }

}  // namespace

ttnn::Tensor score_block(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    const ttnn::Tensor& kv_len,
    const ttnn::Tensor& row_kv_len,
    const ttnn::Tensor* kv_start) {
    const ttnn::ComputeKernelConfig config{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
        .math_approx_mode = false,
        .fp32_dest_acc_en = false,
        .packer_l1_acc = false,
        .dst_full_sync_en = false};
    const std::uint32_t T = k.logical_shape()[2];
    return ttnn::experimental::indexer_score_dsa(
        q,
        k,
        weights,
        T - 32,
        1,
        {},
        config,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        false,
        kv_len,
        row_kv_len,
        kv_start != nullptr ? std::optional<ttnn::Tensor>(*kv_start) : std::nullopt);
}

ttnn::Tensor top512(const ttnn::Tensor& scores, const ttnn::Tensor& valid_len, const ttnn::Tensor* ranges) {
    if (ranges != nullptr) {
        return ttnn::experimental::topk_large_indices(
            rm(scores),
            kIndexTopk,
            std::nullopt,
            std::nullopt,
            0,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            *ranges);
    }
    return ttnn::experimental::topk_large_indices(rm(scores), kIndexTopk, std::nullopt, valid_len);
}

ttnn::Tensor index_block(
    const ttnn::Tensor& q8,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    const ttnn::Tensor& valid_len,
    const ttnn::Tensor& visible,
    const IndexBlock& block,
    std::uint32_t first,
    ttnn::Tensor& picks) {
    const std::uint32_t B = q8.logical_shape()[2];
    ttnn::Tensor scores = score_block(q8, k, weights, valid_len, visible, block.kv_start);
    const bool ranged = block.ranges != nullptr;
    if (block.kind == Candidates::computes) {
        ttnn::Tensor maxima =
            ranged ? ops::candidate_block_maxima(scores, ops::RowRanges{*block.ranges, block.region}, *block.pin, first)
                   : ops::candidate_block_maxima(scores, valid_len, *block.pin, first);
        const ttnn::Tensor blocks = ranged ? ttnn::experimental::topk_large_indices(
                                                 maxima,
                                                 kCandidateTopBlocks,
                                                 std::nullopt,
                                                 std::nullopt,
                                                 0,
                                                 std::nullopt,
                                                 std::nullopt,
                                                 std::nullopt,
                                                 std::nullopt,
                                                 *block.block_ranges)
                                           : ttnn::experimental::topk_large_indices(maxima, kCandidateTopBlocks);
        maxima.deallocate();
        ttnn::experimental::slice_write(
            blocks, *block.candidates, {0, 0, first, 0}, {1, 1, first + B, kCandidateTopBlocks}, kStep);
    } else if (block.kind == Candidates::applies) {
        if (ranged) {
            ops::mask_candidate_blocks(scores, ops::RowRanges{*block.ranges, block.region}, *block.candidates, first);
        } else {
            ops::mask_candidate_blocks(scores, valid_len, *block.candidates, first);
        }
    }
    const ttnn::Tensor top = top512(scores, valid_len, block.ranges);
    ttnn::experimental::slice_write(top, picks, {0, 0, first, 0}, {1, 1, first + B, kIndexTopk}, kStep);
    return scores;
}

}  // namespace ttiom::dense::attn
