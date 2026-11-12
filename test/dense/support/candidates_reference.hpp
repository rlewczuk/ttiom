// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

// The indexer's candidate chain as composite TTNN ops over the whole key capacity, as src/ ran it before
// OP-INDEX-CANDIDATES: the bit-identity reference of ttiom::ops::candidate_block_maxima / mask_candidate_blocks and of
// attn::index_block at layer 20 and 24–36. Each call allocates only transients.
namespace ttiom::test::dense::candidates_reference {

// The constants of one (B, T): nb = T / 8 blocks, padded with -inf to nbp = max(2048, ceil32(nb)) columns
// (topk_large_indices needs k <= n). col_iota: column_iota(T); block_iota [1,1,1,nbp] fp32 TILE (0 .. nbp-1);
// pad_rows [1,1,nbp-nb,B] bf16 ROW_MAJOR -inf (empty when nbp = nb); mask_init [1,1,B,nbp+1] bf16 ROW_MAJOR -inf
// (column nbp takes the sentinels); zeros [1,1,B,2048] bf16 ROW_MAJOR; block_of [T/32,32] u32 ROW_MAJOR (t div 8 in
// row-major order: as [1,T] its one page would be reserved in every DRAM bank, and rows of T/32 entries need not be
// 64-byte aligned, which hung the embedding at T = 4,128).
struct Consts {
    std::uint32_t B, T, nb, nbp;
    ttnn::Tensor col_iota, block_iota, pad_rows, mask_init, zeros, block_of;
};
Consts consts(ttnn::MeshDevice&, std::uint32_t B, std::uint32_t T);

// [1,1,1,T] fp32 TILE 0 .. T-1, the causal mask's column ids (in fp32: above 256 they are not exact in bf16).
ttnn::Tensor column_iota(ttnn::MeshDevice&, std::uint32_t T);

// A step table [R] u32 ROW_MAJOR (visible counts, candidate_pin) as [1,1,R,1] fp32 TILE, exact below 2^24 (kSentinel
// becomes 2^32, which matches no column).
ttnn::Tensor table_column(const ttnn::Tensor& table);

// select_candidate_blocks (model.py 584-611): scores [1,1,B,T] bf16 TILE, unreachable columns -inf; pin [1,1,B,1]
// fp32 TILE, each row's newest block (candidate_pin). The block maxima over 8 columns, the pinned block +inf, their
// top 2,048: [1,1,B,2048] u32 ROW_MAJOR block ids in score order, kSentinel for -inf blocks.
ttnn::Tensor candidate_blocks(const Consts&, const ttnn::Tensor& scores, const ttnn::Tensor& pin);

// The candidate mask (model.py 573-575): scores [1,1,B,T] bf16 TILE plus 0 in the blocks of `blocks` ([1,1,B,2048]
// u32 ROW_MAJOR, as candidate_blocks returns them; sentinels keep nothing) and -inf elsewhere; a new tensor.
ttnn::Tensor mask_candidates(const Consts&, const ttnn::Tensor& scores, const ttnn::Tensor& blocks);

}  // namespace ttiom::test::dense::candidates_reference
