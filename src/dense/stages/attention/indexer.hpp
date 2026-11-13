// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <map>
#include <optional>
#include <string>

#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/stages/attention/candidates.hpp"
#include "dense/stages/attention/rope.hpp"
#include "dense/stages/stage.hpp"

// The indexer (INDEXER spec; model.py 488-611): the index keys of a KV source, and at an index source its q,
// weights, scores, causal and candidate masks, layer 20's candidate blocks and the top-512 its KV Group's layers
// attend to. Part of the attention stage.
namespace ttiom::dense::attn {

// Scores, masks and candidates run in blocks of at most this many q rows, so the scores, the one [rows, T] bf16
// transient, stay near 64 MiB at T = 131,104 (spec § Chunk shape); layer 20's block maxima are an eighth of that.
inline constexpr int kScoreBlockRows = 256;

// A KV source's index keys `keys` [1,1,C,128] bf16 ROW_MAJOR into `copy` [1,1,C+32,128] bfp8_b TILE, the scorer's k:
// the 32 zero rows after them keep indexer_score_dsa's own causal mask off every real key; bfp8_b is exact on the
// FP4-rounded keys (PRECISION findings § Q3). zero_rows: [1,1,32,128] bf16 ROW_MAJOR zeros. The copy (env.shared
// "attn.index_k_tile.<source>") always equals this of the source's index keys: Indexer::keys writes its rows into both
// (write_tile_rows, OP-TILE-ROW-WRITE), and testing::write_state, the one other writer of index keys, retilizes it
// here.
void tile_index_keys(const ttnn::Tensor& keys, const ttnn::Tensor& zero_rows, const ttnn::Tensor& copy);

// tile_index_keys of KV source `source`'s `keys` into its copy in `shared` (StageEnv::shared), when the stack has one.
void retile_index_keys(
    const std::map<std::string, ttnn::Tensor, std::less<>>& shared, int source, const ttnn::Tensor& keys);

class Indexer {
public:
    // Adds "attn.topk512.<g>" [1,1,R,512] u32 ROW_MAJOR per KV Group with an index source (0..511 in every row) and
    // "attn.candidates" [1,1,R,2048] u32 ROW_MAJOR (blocks 0..2047) to env.buffers, the TILE copies of the index keys
    // to env.shared, and the shape's scratch, whatever layers are real.
    explicit Indexer(StageEnv&);

    // Device, on CQ0, at a real KV source after Compressor::run: keys of the step's latents (attn.latent), rotated
    // with the compressor's cos/sin, into the source's index keys and, row by row, their TILE copy.
    void keys(int layer, const ttnn::Tensor& cos, const ttnn::Tensor& sin);

    // Device, on CQ0, at a real index source after its KV source's keys (or without them under PerLayer): q from
    // qr_fp8 rotated with cos/sin (the stage's), weights from attn_in, then per block of rows index_block: scores
    // against the TILE copy over the step's valid columns, the masks, at layer 20 attn.candidates, and the top-512
    // into picks(layer).
    void run(int layer, const ttnn::Tensor& qr_fp8, const ttnn::Tensor& cos, const ttnn::Tensor& sin);

    // The layer's KV Group's top-512 buffer: build_index_list's compressed input.
    ttnn::Tensor& picks(int layer);

private:
    StageEnv& env_;
    ttnn::Tensor trans_;
    ttnn::ComputeKernelConfig lofi_, hifi4_;
    std::optional<ds::Linear> weights_proj_;  // HiFi4, bf16 out, N padded 32 → 512 (ds); unset without an index source
    float eps_;
    // The shape's scratch: q_flat_ [R,4096] bf16 TILE (wq_b), q_heads_ [1,32,R,128] bf16 TILE, q8_ the same in bfp8_b
    // (the scorer's q), weights_padded_ [R,512] bf16 TILE (weights_proj's output), weights_ [R,32] bf16 TILE (its
    // first page at R = 32, a view), k_ [R,128] bf16 TILE and k32_ its fp32 copy (the norm's input).
    ttnn::Tensor q_flat_, q_heads_, q8_, weights_padded_, weights_, k_, k32_;
    RopeScratch q_rope_, k_rope_;
};

}  // namespace ttiom::dense::attn
