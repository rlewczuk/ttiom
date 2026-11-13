// SPDX-License-Identifier: Apache-2.0

#include "dense/stages/hc_shared.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/types.hpp>

namespace ttiom::dense {

namespace {

// The mixes' memory: L1 in the decode segments (R = 32: hc_post and hc_pre read them ≈ 14 µs and 3.6 µs faster per
// call than from DRAM, one 4 KB page per bank), DRAM at prefill's R, where they would take ≈ 120 KB of L1 per core.
tt::tt_metal::MemoryConfig mix_memory(const StageEnv& env) {
    return env.R == 32 ? ttnn::L1_MEMORY_CONFIG : tt::tt_metal::MemoryConfig{};
}

ttnn::Tensor zeros(StageEnv& env, int width, const tt::tt_metal::MemoryConfig& memory) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(width)}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::TILE,
        std::ref(env.device),
        memory);
}

ttnn::Tensor one_hot(StageEnv& env) {
    std::vector<float> rows(static_cast<std::size_t>(env.R) * kStreams, 0.0f);
    for (int r = 0; r < env.R; ++r) {
        rows[static_cast<std::size_t>(r) * kStreams] = 1.0f;
    }
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), kStreams * hc::kColumnPitch}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), mix_memory(env)));
    return ttnn::Tensor::from_vector(hc::to_columns(rows, kStreams), spec, &env.device);
}

ops::SinkhornParams sinkhorn_params(
    const ModelArgs& args, const std::vector<float>& scale, const std::vector<float>& base) {
    ops::SinkhornParams p{
        .scale = {},
        .base = {},
        .iters = static_cast<std::uint32_t>(args.hc_sinkhorn_iters),
        .eps = static_cast<float>(args.hc_eps)};
    std::copy(scale.begin(), scale.end(), p.scale.begin());
    std::copy(base.begin(), base.end(), p.base.begin());
    return p;
}

}  // namespace

HcBuffers hc_buffers(StageEnv& env) {
    if (env.args.hc_mult != kStreams) {
        throw std::invalid_argument(
            "hc: hc_mult " + std::to_string(env.args.hc_mult) + ", the streams buffers hold " +
            std::to_string(kStreams));
    }
    Buffers& b = env.buffers;
    try {
        b.get("pre_mix");
    } catch (const std::out_of_range&) {
        for (const char* name : {"attn_mix_pre", "attn_mix_post", "ffn_mix_post", "pre_mix"}) {
            b.add(name, zeros(env, kStreams * hc::kColumnPitch, mix_memory(env)));
        }
        for (const char* name : {"attn_mix_comb", "ffn_mix_comb"}) {
            b.add(name, zeros(env, kStreams * kStreams * hc::kColumnPitch, mix_memory(env)));
        }
        b.add("one_hot_pre_mix", one_hot(env));
        // DRAM at every R: in L1 the norm is ≈ 0.5 µs faster (opbench block_norm/op-r32-l1in), not worth L1 at R = 32.
        b.add("hc_pre_out", zeros(env, env.args.dim, tt::tt_metal::MemoryConfig{}));
        b.add("hc_mixes", zeros(env, hc::kMixes, mix_memory(env)));
    }
    return {
        .attn_mix_pre = b.get("attn_mix_pre"),
        .attn_mix_post = b.get("attn_mix_post"),
        .attn_mix_comb = b.get("attn_mix_comb"),
        .ffn_mix_post = b.get("ffn_mix_post"),
        .ffn_mix_comb = b.get("ffn_mix_comb"),
        .pre_mix = b.get("pre_mix"),
        .one_hot_pre_mix = b.get("one_hot_pre_mix"),
        .hc_pre_out = b.get("hc_pre_out"),
        .hc_mixes = b.get("hc_mixes")};
}

const PointMap* mix_point_map(int golden_width) {
    static const PointMap four{
        .golden_width = kStreams, .to_golden = {}, .from_golden = {}, .column_pitch = hc::kColumnPitch};
    static const PointMap sixteen{
        .golden_width = kStreams * kStreams, .to_golden = {}, .from_golden = {}, .column_pitch = hc::kColumnPitch};
    if (golden_width == four.golden_width) {
        return &four;
    }
    if (golden_width == sixteen.golden_width) {
        return &sixteen;
    }
    throw std::invalid_argument("hc: no mix of width " + std::to_string(golden_width));
}

std::vector<std::optional<HcSublayer>> hc_sublayers(StageEnv& env, std::string_view prefix, std::string_view norm) {
    std::vector<std::optional<HcSublayer>> out(static_cast<std::size_t>(env.args.n_layers));
    const std::string p(prefix);
    for (int L = 0; L < env.args.n_layers; ++L) {
        if (!env.real.layer(L)) {
            continue;
        }
        const std::vector<float> scale = env.weights.at(L, p + "_scale").to_vector<float>();
        const std::vector<float> base = env.weights.at(L, p + "_base").to_vector<float>();
        if (scale.size() != 3 || base.size() != hc::kMixes) {
            throw std::invalid_argument("hc: layer " + std::to_string(L) + " " + p + "_scale or _base of a wrong size");
        }
        out[static_cast<std::size_t>(L)] = HcSublayer{
            .fn_hi = &env.weights.at(L, p + "_fn.hi"),
            .fn_lo = &env.weights.at(L, p + "_fn.lo"),
            .sinkhorn = sinkhorn_params(env.args, scale, base),
            .norm = &env.weights.at(L, norm)};
    }
    return out;
}

void block_norm(const ttnn::Tensor& in, const ttnn::Tensor& weight, float eps, const ttnn::Tensor& out) {
    // Composite fp32 ops on the SFPU: ttnn::rms_norm with fp32_dest_acc_en missed an fp32 statistic by up to 1.5e-3
    // on golden s2 (HC's statistic check). Torch's order: x · rsqrt(mean(x²) + eps), then · weight, then bf16.
    const ttnn::Tensor y = ttnn::multiply(in, hc::rms_scale(in, eps));
    // An fp32 output: with a bf16 output and a bf16 operand, binary_ng reads the fp32 operand at TF32.
    ttnn::multiply(y, weight, ttnn::DataType::FLOAT32, std::nullopt, y);
    ttnn::typecast(y, ttnn::DataType::BFLOAT16, std::nullopt, out);
}

}  // namespace ttiom::dense
