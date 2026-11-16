// SPDX-License-Identifier: Apache-2.0

#include "dense/stages/attention/compressor.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/binary/binary_composite.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>

#include "dense/stages/attention/common.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/rounding.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::dense::attn {

namespace {

constexpr std::uint32_t kLatent = 512;  // head_dim: the latent's width

ttnn::Tensor zeros(
    ttnn::MeshDevice& device, std::uint32_t rows, std::uint32_t width, ttnn::DataType dtype, ttnn::Layout layout) {
    return ttnn::zeros(ttnn::Shape({1, 1, rows, width}), dtype, layout, std::ref(device), tt::tt_metal::MemoryConfig{});
}

}  // namespace

Compressor::Compressor(StageEnv& env) :
    env_(env),
    tables_(rope_tables(env, RopeKind::Compressed)),
    trans_(trans_mat(env, false)),
    eps_(static_cast<float>(env.args.norm_eps)) {
    const auto R = static_cast<std::uint32_t>(env.R);
    const auto fp32 = ttnn::DataType::FLOAT32;
    const auto bf16 = ttnn::DataType::BFLOAT16;
    const auto tile = ttnn::Layout::TILE;
    const auto rm = ttnn::Layout::ROW_MAJOR;
    ttnn::MeshDevice& d = env.device;
    env.buffers.add("attn.latent", zeros(d, R, kLatent, bf16, tile));
    kv_ = zeros(d, R, kLatent, fp32, tile);
    score_ = zeros(d, R, kLatent, fp32, tile);
    if (!env.per_row()) {  // per_row's partner is KvState::partner
        shift_ = zeros(d, R + 1, 2 * kLatent, fp32, rm);
    }
    partner_kv_rm_ = zeros(d, R, kLatent, fp32, rm);
    partner_score_rm_ = zeros(d, R, kLatent, fp32, rm);
    tmp_ = zeros(d, R, kLatent, fp32, tile);
    latent32_ = zeros(d, R, kLatent, fp32, tile);
    rows_ = zeros(d, R, kLatent, bf16, tile);
    cos2_ = zeros(d, R, kRopeDim, bf16, tile);
    sin2_ = zeros(d, R, kRopeDim, bf16, tile);
    // Every layer's weights have these shapes: the first real layer of each ratio builds its matmul.
    const char* wkv = "attn.compressor.wkv.weight";
    const auto hifi4 = tt::tt_metal::MathFidelity::HiFi4;
    for (int L = 0; L < env.layers.num_layers(); ++L) {
        const LayerInfo& info = env.layers[L];
        if (!env.real.layer(L) || !info.owns_kv) {
            continue;
        }
        if (info.compress_ratio == 2 && !pool_) {
            pool_.emplace(ds::Linear::of(d, wkv, env.weights.at(L, wkv), R, hifi4));
        } else if (info.compress_ratio == 1 && !wkv1_) {
            wkv1_.emplace(ds::Linear::of(d, wkv, env.weights.at(L, wkv), R, hifi4, bf16));
        }
    }
}

void Compressor::run(int layer, const ttnn::Tensor& cos, const ttnn::Tensor& sin, const RopeScratch& scratch) {
    Buffers& b = env_.buffers;
    const Weights& w = env_.weights;
    ttnn::Tensor& latent = b.get("attn.latent");
    const bool pooled = env_.layers[layer].compress_ratio == 2;
    if (pooled) {
        pool2(layer);  // the fp32 pooled kv in kv_
        ttnn::typecast(kv_, ttnn::DataType::BFLOAT16, std::nullopt, latent);
    } else {  // ratio 1: REF's bf16 F.linear
        if (!wkv1_) {
            throw std::logic_error("Compressor::run at layer " + std::to_string(layer) + ": no ratio-1 layer");
        }
        wkv1_->run(b.attn_in, w.at(layer, "attn.compressor.wkv.weight"), latent);
    }
    // RMSNorm as the stage's q_norm and kv_norm: an fp32 copy, ops::block_norm, one bf16 rounding (model.py 485).
    ttnn::typecast(latent, ttnn::DataType::FLOAT32, std::nullopt, latent32_);
    ops::block_norm(latent32_, w.at(layer, "attn.compressor.norm.weight"), eps_, latent);
    env_.point("attn.latent", layer, latent);

    // RoPE at the group's first position (model.py 752-760): group_pos2 at ratio 2, the row's own at ratio 1.
    if (pooled) {
        gather_cos_sin(tables_, env_.tables.group_pos2(), cos2_, sin2_);
    }
    rope_cos_ = pooled ? &cos2_ : &cos;
    rope_sin_ = pooled ? &sin2_ : &sin;
    ttnn::copy(latent, rows_);  // Indexer::keys reads the latent before RoPE
    rope(rows_, *rope_cos_, *rope_sin_, trans_, scratch);
    ops::round_fp4_e2m1(rows_, rows_, ops::Fp4Scale::E4M3_per16);
    ttnn::Tensor rows_rm = ttnn::untilize(rows_);
    env_.point("attn.compress_kv", layer, rows_rm);
    write_compressed_rows(env_.kv, layer, rows_rm);
}

ttnn::Tensor state_slot_rows(const ttnn::Tensor& state, int slot) {
    const auto row = static_cast<std::uint32_t>(slot);
    return ttnn::slice(
        state,
        ttsl::SmallVector<std::uint32_t>{0, 0, row, 0},
        ttsl::SmallVector<std::uint32_t>{1, 1, row + 1, 2 * kLatent},
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

void Compressor::pool2(int layer) {
    if (!pool_) {
        throw std::logic_error("Compressor::pool2 at layer " + std::to_string(layer) + ": no ratio-2 layer");
    }
    const Weights& w = env_.weights;
    const ttnn::Tensor& x = env_.buffers.attn_in;
    const auto R = static_cast<std::uint32_t>(env_.R);
    const ttsl::SmallVector<std::uint32_t> step{1, 1, 1, 1};
    // kv and score: bf16 x bf16 at HiFi4 into fp32, REF's fp32 F.linear on the same values (ARCH § 3.9); x resharded
    // once for both.
    const std::array weights{w.at(layer, "attn.compressor.wkv.weight"), w.at(layer, "attn.compressor.wgate.weight")};
    const std::array outs{kv_, score_};
    pool_->run(x, weights, outs);

    // The partner of row r is row r - 1 of [slot 0; this step's rows] (a chunk's Session: its slot 2s): slot 0 is
    // copied before this step's state write, so row 0 pools with the previous step's last even row (or the reset 0 /
    // -inf). Several Sessions: partner_rows.
    ttnn::Tensor& state = env_.kv.state.compressor_state.at(layer);
    if (env_.per_row()) {
        partner_rows(layer, state);
    } else {
        ttnn::experimental::slice_write(
            state_slot_rows(state, state_slot(env_.kv.chunk_session)),
            shift_,
            {0, 0, 0, 0},
            {1, 1, 1, 2 * kLatent},
            step);
        {
            ttnn::Tensor kv_score = ttnn::untilize(ttnn::concat({kv_, score_}, -1));  // [R,1024] fp32 ROW_MAJOR
            ttnn::experimental::slice_write(kv_score, shift_, {0, 0, 1, 0}, {1, 1, R + 1, 2 * kLatent}, step);
            ttnn::slice(
                shift_,
                ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0},
                ttsl::SmallVector<std::uint32_t>{1, 1, R, kLatent},
                step,
                std::nullopt,
                partner_kv_rm_);
            ttnn::slice(
                shift_,
                ttsl::SmallVector<std::uint32_t>{0, 0, 0, kLatent},
                ttsl::SmallVector<std::uint32_t>{1, 1, R, 2 * kLatent},
                step,
                std::nullopt,
                partner_score_rm_);
            write_compressor_state(env_.kv, layer, kv_score);
        }
    }

    // w = softmax([s_partner, s_self]) per element, pooled = kv_partner·w0 + kv_self·w1, in fp32 in REF's order
    // (model.py 472-474). The partner score is clamped to -FLT_MAX first: exp(-inf - m) of the reset slot is not 0 on
    // the device. score_ and kv_ are overwritten; the state already holds what it needs.
    ttnn::Tensor kv_p = ttnn::to_layout(partner_kv_rm_, ttnn::Layout::TILE);
    ttnn::Tensor s_p = ttnn::to_layout(partner_score_rm_, ttnn::Layout::TILE);
    ttnn::maximum(s_p, -std::numeric_limits<float>::max(), std::nullopt, std::nullopt, s_p);
    ttnn::maximum(s_p, score_, std::nullopt, std::nullopt, tmp_);
    ttnn::subtract(s_p, tmp_, std::nullopt, std::nullopt, s_p);
    ttnn::subtract(score_, tmp_, std::nullopt, std::nullopt, score_);
    ttnn::exp(s_p, false, std::nullopt, s_p);
    ttnn::exp(score_, false, std::nullopt, score_);
    ttnn::add(s_p, score_, std::nullopt, std::nullopt, tmp_);
    ttnn::divide(s_p, tmp_, std::nullopt, std::nullopt, s_p, {}, {}, {}, false);
    ttnn::divide(score_, tmp_, std::nullopt, std::nullopt, score_, {}, {}, {}, false);
    ttnn::multiply(kv_p, s_p, std::nullopt, std::nullopt, kv_p);
    ttnn::multiply(kv_, score_, std::nullopt, std::nullopt, kv_);
    ttnn::add(kv_p, kv_, std::nullopt, std::nullopt, kv_);
}

// Row r's partner is row r - 1 of its own Session, or at a Session's first row its state slot 2s, gathered in
// KvState::partner (A) before this step's state write; then A's halves as v1's shift_ ones.
void Compressor::partner_rows(int layer, const ttnn::Tensor& state) {
    const auto R = static_cast<std::uint32_t>(env_.R);
    const ttsl::SmallVector<std::uint32_t> step{1, 1, 1, 1};
    if (!env_.kv.state.partner) {
        throw std::logic_error("Compressor::partner_rows without KvState::partner");
    }
    const ttnn::Tensor& A = *env_.kv.state.partner;
    ttnn::Tensor kv_score = ttnn::untilize(ttnn::concat({kv_, score_}, -1));  // [R,1024] fp32 ROW_MAJOR
    ops::write_rows(kv_score, env_.tables.partner_rows2(), A, 0);
    ops::write_rows(state, env_.tables.state_src2(), A, 0);
    ttnn::slice(
        A,
        ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0},
        ttsl::SmallVector<std::uint32_t>{1, 1, R, kLatent},
        step,
        std::nullopt,
        partner_kv_rm_);
    ttnn::slice(
        A,
        ttsl::SmallVector<std::uint32_t>{0, 0, 0, kLatent},
        ttsl::SmallVector<std::uint32_t>{1, 1, R, 2 * kLatent},
        step,
        std::nullopt,
        partner_score_rm_);
    write_compressor_state(env_.kv, layer, kv_score);
}

}  // namespace ttiom::dense::attn
