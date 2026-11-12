// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/layer_table.hpp"

// The block-level steps of an index source (INDEXER spec § Computation; model.py 571-611), on one block of B query
// rows against T key columns (T a multiple of 32), with their own entry points for the synthetic check: layer 20's
// candidate blocks, the candidate mask of the later index sources, and the top-512. Composite TTNN ops; each call
// allocates only transients.
namespace ttiom::dense::attn {

inline constexpr std::uint32_t kCandidateTopBlocks = 2048;  // candidate_topk_blocks
inline constexpr std::uint32_t kIndexTopk = 512;            // index_topk

// The constants of one (B, T): nb = T / 8 blocks, padded with -inf to nbp = max(2048, ceil32(nb)) columns
// (topk_large_indices needs k <= n). col_iota: column_iota(T), the caller's (one tensor may serve every shape);
// block_iota [1,1,1,nbp] fp32 TILE (0 .. nbp-1); pad_rows [1,1,nbp-nb,B] bf16
// ROW_MAJOR -inf (empty when nbp = nb); mask_init [1,1,B,nbp+1] bf16 ROW_MAJOR -inf (column nbp takes the
// sentinels); zeros [1,1,B,2048] bf16 ROW_MAJOR; block_of [T/32,32] u32 ROW_MAJOR (t div 8 in
// row-major order: as [1,T] its one page would be reserved in every DRAM bank, and rows of T/32 entries need not be
// 64-byte aligned, which hung the embedding at T = 4,128).
struct CandidateConsts {
    std::uint32_t B, T, nb, nbp;
    ttnn::Tensor col_iota, block_iota, pad_rows, mask_init, zeros, block_of;
};
CandidateConsts candidate_consts(ttnn::MeshDevice&, std::uint32_t B, std::uint32_t T, ttnn::Tensor col_iota);

// [1,1,1,T] fp32 TILE 0 .. T-1, the causal mask's column ids (in fp32: above 256 they are not exact in bf16).
ttnn::Tensor column_iota(ttnn::MeshDevice&, std::uint32_t T);

// A step table [R] u32 ROW_MAJOR (visible counts, candidate_pin) as [1,1,R,1] fp32 TILE, exact below 2^24 (kSentinel
// becomes 2^32, which matches no column).
ttnn::Tensor table_column(const ttnn::Tensor& table);

// select_candidate_blocks (model.py 584-611): scores [1,1,B,T] bf16 TILE, unreachable columns -inf; pin [1,1,B,1]
// fp32 TILE, each row's newest block (candidate_pin). The block maxima over 8 columns, the pinned block +inf, their
// top 2,048: [1,1,B,2048] u32 ROW_MAJOR block ids in score order, kSentinel for -inf blocks.
ttnn::Tensor candidate_blocks(const CandidateConsts&, const ttnn::Tensor& scores, const ttnn::Tensor& pin);

// The candidate mask (model.py 573-575): scores [1,1,B,T] bf16 TILE plus 0 in the blocks of `blocks` ([1,1,B,2048]
// u32 ROW_MAJOR, as candidate_blocks returns them; sentinels keep nothing) and -inf elsewhere; a new tensor.
ttnn::Tensor mask_candidates(const CandidateConsts&, const ttnn::Tensor& scores, const ttnn::Tensor& blocks);

// The scores of one block (model.py 557-559): q [1,32,B,128] and k [1,1,T,128] bfp8_b TILE (k's last 32 rows zero, so
// the op's own causal mask, given chunk_start_idx T - 32, masks none of the others), weights [1,1,B,32] bf16 TILE with
// the 1/64 scale folded in. indexer_score_dsa with the bf16 DEST it requires (ARCH § 3.9's exception), at HiFi2:
// against fp64 at 131,104 keys LoFi missed by 2.3e-2 rel. L2 (it truncates the bf16 weights), HiFi2 7.5e-3, HiFi4
// 8.5e-3 (dense_indexer_full). kv_len [1,1] u32 (the step's valid_len) and row_kv_len [B] u32 (the rows' visible
// counts), both ROW_MAJOR in DRAM and read on the device, so a replay follows them: [1,1,B,T] bf16 ROW_MAJOR, only the
// columns below min(ceil32(kv_len), T) written (the rest hold stale bytes; work scales with that prefix), -inf at
// t >= row_kv_len[s] among them.
ttnn::Tensor score_block(
    const ttnn::Tensor& q,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    const ttnn::Tensor& kv_len,
    const ttnn::Tensor& row_kv_len);

// The top-512 (model.py 578-581): scores [1,1,B,T] bf16 (any layout), valid_len [1,1] u32 ROW_MAJOR (columns from it on
// are not read). [1,1,B,512] u32 ROW_MAJOR in score order, -inf picks and missing ones kSentinel.
ttnn::Tensor top512(const ttnn::Tensor& scores, const ttnn::Tensor& valid_len);

// What one index source's block needs beyond its scores, by its layer's Candidates kind. computes: cc, pin (the
// block's rows of candidate_pin, [B] u32 ROW_MAJOR) and candidates (written); applies: cc and candidates (read);
// candidates [1,1,R,2048] u32 ROW_MAJOR, the whole step's.
struct IndexBlock {
    Candidates kind = Candidates::none;
    const CandidateConsts* cc = nullptr;
    const ttnn::Tensor* pin = nullptr;
    ttnn::Tensor* candidates = nullptr;
};

// The query rows first .. first+B of an index source (model.py 557-581): score_block(q8, k, weights, valid_len,
// visible), q8 and weights the block's rows, visible their [B] visible counts. At computes the causal mask over all
// of T (candidate_blocks reads every column, the stale ones too), then the candidate blocks into those rows of
// *candidates; at applies their candidate mask; then the top-512 into those rows of picks [1,1,R,512]. The op's
// row_kv_len is the causal mask everywhere else, and top512 reads no column past valid_len. Returns the scores the
// top-512 read: ROW_MAJOR at none, TILE otherwise, the columns from ceil32(valid_len) on stale but at computes.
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
