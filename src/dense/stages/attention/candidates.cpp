// SPDX-License-Identifier: Apache-2.0

#include "dense/stages/attention/candidates.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/binary/binary_composite.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include "ttnn_compat/indexer_ops.hpp"

#include "dense/stages/attention/common.hpp"
#include "dense/step_tables.hpp"
#include "ttnn_compat/scatter.hpp"

namespace ttiom::dense::attn {

namespace {

constexpr auto kBlock = static_cast<std::uint32_t>(kCandidateBlock);
constexpr float kInf = std::numeric_limits<float>::infinity();
const ttsl::SmallVector<std::uint32_t> kStep{1, 1, 1, 1};

ttnn::Shape shape4(std::uint32_t rows, std::uint32_t width) { return ttnn::Shape({1, 1, rows, width}); }

ttnn::Tensor rm(const ttnn::Tensor& t) { return ttnn::to_layout(t, ttnn::Layout::ROW_MAJOR); }
ttnn::Tensor tile(const ttnn::Tensor& t) { return ttnn::to_layout(t, ttnn::Layout::TILE); }

ttnn::Tensor rows_of(const ttnn::Tensor& t, std::uint32_t first, std::uint32_t count) {
    const auto& s = t.logical_shape();
    return ttnn::slice(
        t,
        ttsl::SmallVector<std::uint32_t>{0, 0, first, 0},
        ttsl::SmallVector<std::uint32_t>{s[0], s[1], first + count, s[3]},
        kStep);
}

}  // namespace

ttnn::Tensor column_iota(ttnn::MeshDevice& device, std::uint32_t T) {
    std::vector<float> v(T);
    for (std::uint32_t i = 0; i < T; ++i) {
        v[i] = static_cast<float>(i);
    }
    return upload(device, std::move(v), shape4(1, T), ttnn::DataType::FLOAT32, ttnn::Layout::TILE);
}

CandidateConsts candidate_consts(ttnn::MeshDevice& device, std::uint32_t B, std::uint32_t T, ttnn::Tensor col_iota) {
    const std::uint32_t nb = T / kBlock;
    const std::uint32_t nbp = std::max(kCandidateTopBlocks, (nb + 31) / 32 * 32);
    std::vector<float> iota(nbp);
    for (std::uint32_t i = 0; i < nbp; ++i) {
        iota[i] = static_cast<float>(i);
    }
    std::vector<std::uint32_t> block_of(T);
    for (std::uint32_t t = 0; t < T; ++t) {
        block_of[t] = t / kBlock;
    }
    const auto bf16 = ttnn::DataType::BFLOAT16;
    CandidateConsts c{
        .B = B,
        .T = T,
        .nb = nb,
        .nbp = nbp,
        .col_iota = std::move(col_iota),
        .block_iota = upload(device, std::move(iota), shape4(1, nbp), ttnn::DataType::FLOAT32, ttnn::Layout::TILE),
        .pad_rows = ttnn::Tensor(),
        .mask_init = filled(
            device, static_cast<int>(B), static_cast<int>(nbp + 1), bfloat16(-kInf), bf16, ttnn::Layout::ROW_MAJOR),
        .zeros = filled(
            device,
            static_cast<int>(B),
            static_cast<int>(kCandidateTopBlocks),
            bfloat16(0.0f),
            bf16,
            ttnn::Layout::ROW_MAJOR),
        .block_of = upload(device, std::move(block_of), ttnn::Shape({T / 32, 32}), ttnn::DataType::UINT32),
    };
    if (nbp > nb) {
        c.pad_rows = filled(
            device, static_cast<int>(nbp - nb), static_cast<int>(B), bfloat16(-kInf), bf16, ttnn::Layout::ROW_MAJOR);
    }
    return c;
}

ttnn::Tensor table_column(const ttnn::Tensor& table) {
    const std::uint32_t R = table.logical_shape()[-1];
    const ttnn::Tensor row = ttnn::typecast(tile(ttnn::reshape(table, shape4(1, R))), ttnn::DataType::FLOAT32);
    return ttnn::transpose(row, -2, -1);
}

ttnn::Tensor candidate_blocks(const CandidateConsts& c, const ttnn::Tensor& scores, const ttnn::Tensor& pin) {
    // Block maxima on the transpose: [T, B] ROW_MAJOR viewed as [nb, 8B], whose row j holds positions 8j .. 8j+7
    // of every query, so the maximum over its 8 column slices of B is block j (model.py 597-599).
    ttnn::Tensor maxima;
    {
        const ttnn::Tensor view = ttnn::reshape(rm(ttnn::transpose(scores, -2, -1)), shape4(c.nb, kBlock * c.B));
        for (std::uint32_t i = 0; i < kBlock; ++i) {
            const ttnn::Tensor part = tile(ttnn::slice(
                view,
                ttsl::SmallVector<std::uint32_t>{0, 0, 0, i * c.B},
                ttsl::SmallVector<std::uint32_t>{1, 1, c.nb, (i + 1) * c.B},
                kStep));
            maxima = i == 0 ? part : ttnn::maximum(maxima, part);
        }
    }
    // -inf blocks up to nbp, back to [B, nbp], the pinned block +inf (model.py 603-604), then the top 2,048.
    ttnn::Tensor padded = c.nbp > c.nb ? ttnn::concat({rm(maxima), c.pad_rows}, 2) : rm(maxima);
    maxima.deallocate();
    const ttnn::Tensor rows = ttnn::transpose(tile(padded), -2, -1);
    padded.deallocate();
    const ttnn::Tensor pinned = ttnn::where(ttnn::eq(c.block_iota, pin, ttnn::DataType::BFLOAT16), kInf, rows);
    return ttnn::experimental::topk_large_indices(rm(pinned), kCandidateTopBlocks);
}

ttnn::Tensor mask_candidates(const CandidateConsts& c, const ttnn::Tensor& scores, const ttnn::Tensor& blocks) {
    // Sentinel ids go to the spare column nbp (in fp32, exact for ids below 2^24): scatter takes no -1.
    const ttnn::Tensor ids = rm(ttnn::typecast(
        ttnn::minimum(ttnn::typecast(tile(blocks), ttnn::DataType::FLOAT32), static_cast<float>(c.nbp)),
        ttnn::DataType::UINT32));
    // Per block 0 (kept) or -inf, [B, nbp+1]; transposed to [nbp+1, B] rows, which an embedding by t div 8 spreads
    // over the T columns of the transpose.
    ttnn::Tensor kept = ttnn::scatter(c.mask_init, -1, ids, c.zeros);
    const ttnn::Tensor table = ttnn::reshape(rm(ttnn::transpose(tile(kept), -2, -1)), ttnn::Shape({c.nbp + 1, c.B}));
    kept.deallocate();
    ttnn::Tensor spread = ttnn::embedding(c.block_of, table, std::nullopt, ttnn::Layout::TILE);
    const ttnn::Tensor mask = ttnn::transpose(ttnn::reshape(spread, shape4(c.T, c.B)), -2, -1);
    spread.deallocate();
    return ttnn::add(scores, mask);
}

ttnn::Tensor score_block(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    const ttnn::Tensor& kv_len,
    const ttnn::Tensor& row_kv_len) {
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
        row_kv_len);
}

ttnn::Tensor top512(const ttnn::Tensor& scores, const ttnn::Tensor& valid_len) {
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
    ttnn::Tensor scores = score_block(q8, k, weights, valid_len, visible);
    if (block.kind == Candidates::computes) {
        const ttnn::Tensor future = ttnn::ge(block.cc->col_iota, table_column(visible), ttnn::DataType::BFLOAT16);
        scores = ttnn::where(future, -kInf, tile(scores));
        const ttnn::Tensor blocks = candidate_blocks(*block.cc, scores, table_column(*block.pin));
        ttnn::experimental::slice_write(
            blocks, *block.candidates, {0, 0, first, 0}, {1, 1, first + B, kCandidateTopBlocks}, kStep);
    } else if (block.kind == Candidates::applies) {
        const bool whole = block.candidates->logical_shape()[2] == B;
        scores =
            mask_candidates(*block.cc, tile(scores), whole ? *block.candidates : rows_of(*block.candidates, first, B));
    }
    const ttnn::Tensor top = top512(scores, valid_len);
    ttnn::experimental::slice_write(top, picks, {0, 0, first, 0}, {1, 1, first + B, kIndexTopk}, kStep);
    return scores;
}

}  // namespace ttiom::dense::attn
