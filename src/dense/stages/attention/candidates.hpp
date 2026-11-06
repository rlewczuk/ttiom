// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

// The block-level steps of an index source (INDEXER spec § Computation; model.py 571-611), on one block of B query
// rows against T key columns (T a multiple of 32), with their own entry points for the synthetic check: layer 20's
// candidate blocks, the candidate mask of the later index sources, and the top-512. Composite TTNN ops; each call
// allocates only transients.
namespace ttiom::dense::attn {

inline constexpr std::uint32_t kCandidateTopBlocks = 2048;  // candidate_topk_blocks
inline constexpr std::uint32_t kIndexTopk = 512;            // index_topk

// The constants of one (B, T): nb = T / 8 blocks, padded with -inf to nbp = max(2048, ceil32(nb)) columns
// (topk_large_indices needs k <= n). block_iota [1,1,1,nbp] fp32 TILE (0 .. nbp-1); pad_rows [1,1,nbp-nb,B] bf16
// ROW_MAJOR -inf (empty when nbp = nb); mask_init [1,1,B,nbp+1] bf16 ROW_MAJOR -inf (column nbp takes the
// sentinels); zeros [1,1,B,2048] bf16 ROW_MAJOR; block_of [T/32,32] u32 ROW_MAJOR (t div 8 in
// row-major order: as [1,T] its one page would be reserved in every DRAM bank, and rows of T/32 entries need not be
// 64-byte aligned, which hung the embedding at T = 4,128).
struct CandidateConsts {
    std::uint32_t B, T, nb, nbp;
    ttnn::Tensor block_iota, pad_rows, mask_init, zeros, block_of;
};
CandidateConsts candidate_consts(ttnn::MeshDevice&, std::uint32_t B, std::uint32_t T);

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
// 8.5e-3 (dense_indexer_full). [1,1,B,T] bf16 ROW_MAJOR; the op's own mask may put -inf on the zero rows' columns.
ttnn::Tensor score_block(const ttnn::Tensor& q, const ttnn::Tensor& k, const ttnn::Tensor& weights);

// The top-512 (model.py 578-581): scores [1,1,B,T] bf16 TILE, valid_len [1,1] u32 ROW_MAJOR (columns from it on
// are not read). [1,1,B,512] u32 ROW_MAJOR in score order, -inf picks and missing ones kSentinel.
ttnn::Tensor top512(const ttnn::Tensor& scores, const ttnn::Tensor& valid_len);

}  // namespace ttiom::dense::attn
