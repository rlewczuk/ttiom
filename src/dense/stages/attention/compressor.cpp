// SPDX-License-Identifier: Apache-2.0

#include "dense/stages/attention/compressor.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/binary/binary_composite.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/stages/attention/common.hpp"
#include "dense/stages/hc_shared.hpp"
#include "ttiom/ops/rounding.hpp"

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
    hifi4_(compute_config(tt::tt_metal::MathFidelity::HiFi4)),
    eps_(static_cast<float>(env.args.norm_eps)) {
    const auto R = static_cast<std::uint32_t>(env.R);
    const auto fp32 = ttnn::DataType::FLOAT32;
    const auto bf16 = ttnn::DataType::BFLOAT16;
    const auto tile = ttnn::Layout::TILE;
    const auto rm = ttnn::Layout::ROW_MAJOR;
    ttnn::MeshDevice& d = env.device;
    env.buffers.add("attn.latent", zeros(d, R, kLatent, bf16, tile));
    std::vector<std::uint32_t> iota(static_cast<std::size_t>(R) * kCompressedTopk);
    for (std::size_t i = 0; i < iota.size(); ++i) {
        iota[i] = static_cast<std::uint32_t>(i % kCompressedTopk);
    }
    env.buffers.add(
        "attn.compressed_iota",
        upload(d, std::move(iota), ttnn::Shape({1, 1, R, kCompressedTopk}), ttnn::DataType::UINT32));
    kv_ = zeros(d, R, kLatent, fp32, tile);
    score_ = zeros(d, R, kLatent, fp32, tile);
    shift_ = zeros(d, R + 1, 2 * kLatent, fp32, rm);
    partner_kv_rm_ = zeros(d, R, kLatent, fp32, rm);
    partner_score_rm_ = zeros(d, R, kLatent, fp32, rm);
    tmp_ = zeros(d, R, kLatent, fp32, tile);
    latent32_ = zeros(d, R, kLatent, fp32, tile);
    cos2_ = zeros(d, R, kRopeDim, bf16, tile);
    sin2_ = zeros(d, R, kRopeDim, bf16, tile);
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
        ttnn::linear(
            b.attn_in,
            w.at(layer, "attn.compressor.wkv.weight"),
            std::nullopt,
            false,
            false,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            hifi4_,
            std::nullopt,
            std::nullopt,
            latent);
    }
    // RMSNorm as the stage's q_norm and kv_norm: an fp32 copy, HC's block_norm, one bf16 rounding (model.py 485).
    ttnn::typecast(latent, ttnn::DataType::FLOAT32, std::nullopt, latent32_);
    block_norm(latent32_, w.at(layer, "attn.compressor.norm.weight"), eps_, latent);
    env_.point("attn.latent", layer, latent);

    // RoPE at the group's first position (model.py 752-760): group_pos2 at ratio 2, the row's own at ratio 1.
    if (pooled) {
        gather_cos_sin(tables_, env_.tables.group_pos2(), cos2_, sin2_);
    }
    ttnn::Tensor rows = rope(latent, pooled ? cos2_ : cos, pooled ? sin2_ : sin, trans_, scratch);
    ops::round_fp4_e2m1(rows, rows, ops::Fp4Scale::E4M3_per16);
    ttnn::Tensor rows_rm = ttnn::untilize(rows);
    rows.deallocate();
    env_.point("attn.compress_kv", layer, rows_rm);
    write_compressed_rows(env_.kv, layer, rows_rm);
}

void Compressor::pool2(int layer) {
    const Weights& w = env_.weights;
    const ttnn::Tensor& x = env_.buffers.attn_in;
    const auto R = static_cast<std::uint32_t>(env_.R);
    const ttsl::SmallVector<std::uint32_t> step{1, 1, 1, 1};
    // kv and score: bf16 x bf16 at HiFi4 into fp32, REF's fp32 F.linear on the same values (ARCH § 3.9).
    for (auto [name, out] :
         {std::pair{"attn.compressor.wkv.weight", &kv_}, {"attn.compressor.wgate.weight", &score_}}) {
        ttnn::linear(
            x,
            w.at(layer, name),
            std::nullopt,
            false,
            false,
            std::nullopt,
            ttnn::DataType::FLOAT32,
            std::nullopt,
            std::nullopt,
            hifi4_,
            std::nullopt,
            std::nullopt,
            *out);
    }

    // The partner of row r is row r - 1 of [slot 0; this step's rows]: slot 0 is copied before this step's state
    // write, so row 0 pools with the previous step's last even row (or the reset 0 / -inf).
    ttnn::Tensor& state = env_.kv.state.compressor_state.at(layer);
    ttnn::experimental::slice_write(
        ttnn::slice(
            state,
            ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0},
            ttsl::SmallVector<std::uint32_t>{1, 1, 1, 2 * kLatent},
            step),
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

}  // namespace ttiom::dense::attn
