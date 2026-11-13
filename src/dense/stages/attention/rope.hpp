// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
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

// rotary_embedding_llama's [32,32] pair-swap matrix, row-major: T[2i,2i+1] = 1, T[2i+1,2i] = -1, so x·cos + (x·T)·sin
// rotates adjacent pairs; its transpose (`inverse`) rotates back with the same cos and sin.
std::vector<bfloat16> trans_matrix(bool inverse);

// trans_matrix on the device, [1,1,32,32] bf16 TILE, in StageEnv::shared.
ttnn::Tensor trans_mat(StageEnv&, bool inverse);

// cos and sin at the step's positions, [1,1,R,64] bf16 TILE, preallocated; pos [1,R] u32 ROW_MAJOR.
void gather_cos_sin(const RopeTables&, const ttnn::Tensor& pos, ttnn::Tensor& cos, ttnn::Tensor& sin);

// rope's preallocated slice output for an x of [1,H,R,D]: rot [1,H,R,64] bf16 TILE, or none at R = 32, where the
// slice is a transient instead: ttnn::slice into a preallocated output runs a slice and a copy. The transient is
// 256 KiB at q; at R = 2,048 it would be 16 MiB, so that shape keeps the buffer.
struct RopeScratch {
    std::optional<ttnn::Tensor> rot;
};
RopeScratch rope_scratch(ttnn::MeshDevice&, std::uint32_t heads, std::uint32_t R);

// Rotates the last 64 dims of every head of x [1,H,R,D] (bf16 TILE, DRAM- or L1-interleaved, D a multiple of 32 above
// 64) in place by cos/sin [1,1,R,64] TILE, the inverse rotation with trans_mat(env, true); HiFi4, fp32 accumulation.
// Those dims are tile columns D/32 − 2 and D/32 − 1 of each head's tile rows, so on x's ROW_MAJOR page view [1, H·R/32,
// D/32, 1024] (hc::page_view) they are two rows: a slice of them (into scratch.rot's view: a slice and a copy; without
// scratch.rot a transient viewed as TILE), rotary_embedding_llama (its result a transient: it takes no output) and a
// slice_write of that back; 4 programs with scratch.rot, 3 without.
void rope(
    const ttnn::Tensor& x,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    const RopeScratch& scratch);

}  // namespace ttiom::dense::attn
