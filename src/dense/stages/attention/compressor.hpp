// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <ttnn/tensor/tensor.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/stages/attention/rope.hpp"
#include "dense/stages/stage.hpp"

// The KV compressor of a KV source (COMPRESS spec; model.py 429-485, 740-764): the step's latents, the compressed
// rows of its KV Group and, at ratio 2, the compressor state. Part of the attention stage.
namespace ttiom::dense::attn {

class Compressor {
public:
    // Adds "attn.latent" [1,1,R,512] bf16 TILE (the latent before RoPE, the index keys' input) to env.buffers, and
    // allocates the shape's scratch, whatever layers are real.
    explicit Compressor(StageEnv&);

    // Device, on CQ0, at a real KV source after its window write: the latents of every row into attn.latent, the
    // RoPE'd FP4-rounded rows (attn.compress_kv) into the KV Group's compressed rows, and at ratio 2 the state.
    // cos, sin: the stage's compressed-kind cos/sin at the step's positions (ratio 1's RoPE positions); scratch:
    // a RopeScratch for [1,1,R,512].
    void run(int layer, const ttnn::Tensor& cos, const ttnn::Tensor& sin, const RopeScratch& scratch);

    // The cos and sin the last run rotated its rows with (the group's first position): the index keys' (model.py
    // 537-545). At ratio 1 they are run's cos and sin: valid while those live; at ratio 2, until the next run.
    const ttnn::Tensor& rope_cos() const { return *rope_cos_; }
    const ttnn::Tensor& rope_sin() const { return *rope_sin_; }

private:
    void pool2(int layer);  // ratio 2: kv, score, the partner shift, the softmax pooling and the state write
    void partner_rows(int layer, const ttnn::Tensor& state);  // pool2's partners and state write at per_row()

    StageEnv& env_;
    RopeTables tables_;
    ttnn::Tensor trans_;
    // HiFi4 DRAM-sharded matmuls (ds), unset without a real layer of their ratio: pool_ runs wkv and wgate into fp32
    // at ratio 2, wkv1_ runs wkv into the bf16 latent at ratio 1.
    std::optional<ds::Linear> pool_, wkv1_;
    float eps_;
    // The shape's scratch: kv_ and score_ [R,512] fp32 TILE (wkv, wgate); shift_ [R+1,1024] fp32 ROW_MAJOR (row 0
    // the state's slot 0, then the step's kv ‖ score; v1 only); partner_kv_rm_, partner_score_rm_ [R,512] fp32
    // ROW_MAJOR (shift_'s rows 0..R-1); tmp_ [R,512] fp32 TILE; latent32_ [R,512] fp32 TILE (the norm's input); rows_
    // [R,512] bf16 TILE (the latent's copy that RoPE rotates in place); cos2_, sin2_ [R,64] bf16 TILE at group_pos2.
    ttnn::Tensor kv_, score_, shift_, partner_kv_rm_, partner_score_rm_, tmp_, latent32_, rows_, cos2_, sin2_;
    const ttnn::Tensor *rope_cos_ = nullptr, *rope_sin_ = nullptr;
};

// Slot `slot` of a ratio-2 compressor state [1,1,2N,1024]: the [1,1,1,1024] slice pool2 takes its partner from. The
// slice's start is part of its program hash, so each slot compiles a program of its own.
ttnn::Tensor state_slot_rows(const ttnn::Tensor& state, int slot);

}  // namespace ttiom::dense::attn
