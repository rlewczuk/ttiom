// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/model_args.hpp"
#include "dense/stages/stage.hpp"

namespace ttiom::dense::attn {

inline constexpr int kRopeDim = 64;  // rope_head_dim: the last 64 dims of a head rotate, as adjacent pairs

// Window: rope_theta without YaRN (ratio-0 layers). Compressed: compress_rope_theta with YaRN (model.py 642-650).
// NOLINTNEXTLINE(performance-enum-size): the Spec's declaration
enum class RopeKind { Window, Compressed };

// precompute_freqs_cis's 32 frequencies in fp32, its order of fp32 operations (model.py 368-389).
std::array<float, kRopeDim / 2> rope_freqs(const ModelArgs&, RopeKind);

// cos (or sin) of positions first_pos .. first_pos + count - 1, [count, 64] row-major: angles in fp32 as
// precompute_freqs_cis forms them, cos/sin in double, rounded to bf16 (nearest even); each pair's value twice.
std::vector<bfloat16> rope_table(const ModelArgs&, RopeKind, bool sine, std::int64_t first_pos, std::int64_t count);

// One kind's tables on the device: [context_length, 64] bf16 ROW_MAJOR, in StageEnv::shared ("attn.rope.<kind>.cos",
// ".sin"), uploaded by the first call of either shape.
struct RopeTables {
    ttnn::Tensor cos, sin;
};
RopeTables rope_tables(StageEnv&, RopeKind);

// rotary_embedding_llama's [1,1,32,32] bf16 TILE pair-swap matrix: T[2i,2i+1] = 1, T[2i+1,2i] = -1, so x·cos +
// (x·T)·sin rotates adjacent pairs; its transpose rotates back (the same cos and sin). In StageEnv::shared.
ttnn::Tensor trans_mat(StageEnv&, bool inverse);

// cos and sin at the step's positions, [1,1,R,64] bf16 TILE, preallocated; pos [1,R] u32 ROW_MAJOR.
void gather_cos_sin(const RopeTables&, const ttnn::Tensor& pos, ttnn::Tensor& cos, ttnn::Tensor& sin);

// rope's preallocated slice outputs for an x of [1,H,R,D]: nope [1,H,R,D-64] and rot [1,H,R,64], bf16 TILE.
struct RopeScratch {
    ttnn::Tensor nope, rot;
};
RopeScratch rope_scratch(ttnn::MeshDevice&, std::uint32_t heads, std::uint32_t R, std::uint32_t D);

// x [1,H,R,D] bf16 TILE, D > 64, with the last 64 dims of every head rotated by cos/sin [1,1,R,64] TILE, the inverse
// rotation with trans_mat(env, true). The slices go into `scratch`; the rotation and the result are transients
// (rotary_embedding_llama and ttnn::concat take no output). HiFi4, fp32 accumulation.
ttnn::Tensor rope(
    const ttnn::Tensor& x,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    const RopeScratch& scratch);

}  // namespace ttiom::dense::attn
