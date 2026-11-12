// SPDX-License-Identifier: Apache-2.0

#include "dense/stages/attention/indexer.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/hc.hpp"
#include "dense/stages/attention/common.hpp"
#include "dense/stages/hc_shared.hpp"
#include "ttiom/ops/rounding.hpp"

namespace ttiom::dense::attn {

namespace {

constexpr std::uint32_t kHeadsI = 32;      // index_n_heads
constexpr std::uint32_t kDimI = 128;       // index_head_dim
constexpr std::uint32_t kKeyPad = 32;      // zero key rows after a TILE copy's compressed rows
constexpr float kWeightScale = 1.0f / 64;  // index_head_dim^-0.5 · index_n_heads^-0.5, exact in bf16 (model.py 556)
const ttsl::SmallVector<std::uint32_t> kStep{1, 1, 1, 1};

ttnn::Tensor zeros(ttnn::MeshDevice& d, std::uint32_t h, std::uint32_t rows, std::uint32_t width, ttnn::DataType t) {
    return ttnn::zeros(
        ttnn::Shape({1, h, rows, width}), t, ttnn::Layout::TILE, std::ref(d), tt::tt_metal::MemoryConfig{});
}

ttnn::Tensor& shared(StageEnv& env, const std::string& name, const std::function<ttnn::Tensor()>& make) {
    auto it = env.shared.find(name);
    if (it == env.shared.end()) {
        it = env.shared.emplace(name, make()).first;
    }
    return it->second;
}

std::string tile_name(int source) { return "attn.index_k_tile." + std::to_string(source); }

// The rows of a KV source's index keys and so of its group's compressed rows.
std::uint32_t key_rows(const LayerTable& t, int source) {
    return static_cast<std::uint32_t>(t.groups()[t[source].kv_group].compressed_rows);
}

std::vector<std::uint32_t> iota_rows(int R, std::uint32_t width) {
    std::vector<std::uint32_t> v(static_cast<std::size_t>(R) * width);
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<std::uint32_t>(i % width);
    }
    return v;
}

void linear(const ttnn::Tensor& x, const ttnn::Tensor& w, const ttnn::ComputeKernelConfig& config, ttnn::Tensor& out) {
    ttnn::linear(
        x,
        w,
        std::nullopt,
        false,
        false,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        config,
        std::nullopt,
        std::nullopt,
        out);
}

ttnn::Tensor rows_of(const ttnn::Tensor& t, std::uint32_t first, std::uint32_t count) {
    const auto& s = t.logical_shape();
    return ttnn::slice(
        t,
        ttsl::SmallVector<std::uint32_t>{0, 0, first, 0},
        ttsl::SmallVector<std::uint32_t>{s[0], s[1], first + count, s[3]},
        kStep);
}

}  // namespace

Indexer::Indexer(StageEnv& env) :
    env_(env),
    trans_(trans_mat(env, false)),
    lofi_(compute_config(tt::tt_metal::MathFidelity::LoFi)),
    hifi4_(compute_config(tt::tt_metal::MathFidelity::HiFi4)),
    eps_(static_cast<float>(env.args.norm_eps)) {
    ttnn::MeshDevice& d = env.device;
    const auto R = static_cast<std::uint32_t>(env.R);
    const auto bf16 = ttnn::DataType::BFLOAT16;
    const LayerTable& t = env.layers;
    bool candidates = false;
    std::set<int> groups;
    for (int L = 0; L < t.num_layers(); ++L) {
        const LayerInfo& info = t[L];
        candidates = candidates || info.candidates != Candidates::none;
        if (info.computes_topk && groups.insert(info.kv_group).second) {
            env.buffers.add(
                "attn.topk512." + std::to_string(info.kv_group),
                upload(d, iota_rows(env.R, kIndexTopk), ttnn::Shape({1, 1, R, kIndexTopk}), ttnn::DataType::UINT32));
        }
        if (info.owns_kv && info.compress_ratio != 0) {
            const std::uint32_t T = key_rows(t, L) + kKeyPad;
            shared(env, tile_name(L), [&] { return zeros(d, 1, T, kDimI, ttnn::DataType::BFLOAT8_B); });
            shared(env, "attn.indexer.col_iota." + std::to_string(T), [&] {
                std::vector<float> v(T);
                for (std::uint32_t i = 0; i < T; ++i) {
                    v[i] = static_cast<float>(i);
                }
                return upload(d, std::move(v), ttnn::Shape({1, 1, 1, T}), ttnn::DataType::FLOAT32, ttnn::Layout::TILE);
            });
            if (info.candidates == Candidates::computes) {
                candidates_ = candidate_consts(d, std::min<std::uint32_t>(R, kScoreBlockRows), T);
            }
        }
    }
    shared(env, "attn.indexer.zero_keys", [&] {
        return filled(
            d, static_cast<int>(kKeyPad), static_cast<int>(kDimI), bfloat16(0.0f), bf16, ttnn::Layout::ROW_MAJOR);
    });
    if (candidates) {
        env.buffers.add(
            "attn.candidates",
            upload(
                d,
                iota_rows(env.R, kCandidateTopBlocks),
                ttnn::Shape({1, 1, R, kCandidateTopBlocks}),
                ttnn::DataType::UINT32));
    }
    q_flat_ = zeros(d, 1, R, kHeadsI * kDimI, bf16);
    q_heads_ =
        R == 32 ? hc::page_view(q_flat_, ttnn::Shape({1, kHeadsI, R, kDimI})) : zeros(d, kHeadsI, R, kDimI, bf16);
    q8_ = zeros(d, kHeadsI, R, kDimI, ttnn::DataType::BFLOAT8_B);
    weights_ = zeros(d, 1, R, kHeadsI, bf16);
    k_ = zeros(d, 1, R, kDimI, bf16);
    k32_ = zeros(d, 1, R, kDimI, ttnn::DataType::FLOAT32);
    q_rope_ = rope_scratch(d, kHeadsI, R);
    k_rope_ = rope_scratch(d, 1, R);
}

ttnn::Tensor& Indexer::picks(int layer) {
    return env_.buffers.get("attn.topk512." + std::to_string(env_.layers[layer].kv_group));
}

void Indexer::keys(int layer, const ttnn::Tensor& cos, const ttnn::Tensor& sin) {
    const Weights& w = env_.weights;
    // rms_norm(wk(latent), k_norm) as the stage's norms: bf16 x bf16 at HiFi4, an fp32 copy, HC's block_norm.
    linear(env_.buffers.get("attn.latent"), w.at(layer, "attn.indexer.wk.weight"), hifi4_, k_);
    ttnn::typecast(k_, ttnn::DataType::FLOAT32, std::nullopt, k32_);
    block_norm(k32_, w.at(layer, "attn.indexer.k_norm.weight"), eps_, k_);
    rope(k_, cos, sin, trans_, k_rope_);
    ops::round_fp4_e2m1(k_, k_, ops::Fp4Scale::E8M0_per32);
    env_.point("indexer.k", layer, k_);
    {
        const ttnn::Tensor k_rm = ttnn::untilize(k_);
        write_index_key_rows(env_.kv, layer, k_rm);
        write_index_key_tile_rows(env_.kv, layer, k_rm, env_.shared.at(tile_name(layer)));
    }
}

void tile_index_keys(const ttnn::Tensor& keys, const ttnn::Tensor& zero_rows, const ttnn::Tensor& copy) {
    ttnn::Tensor rows = ttnn::concat({keys, zero_rows}, 2);
    const ttnn::Tensor t = ttnn::to_layout(rows, ttnn::Layout::TILE);
    rows.deallocate();
    ttnn::typecast(t, ttnn::DataType::BFLOAT8_B, std::nullopt, copy);
}

void retile_index_keys(
    const std::map<std::string, ttnn::Tensor, std::less<>>& shared, int source, const ttnn::Tensor& keys) {
    const auto copy = shared.find(tile_name(source));
    if (copy != shared.end()) {
        tile_index_keys(keys, shared.at("attn.indexer.zero_keys"), copy->second);
    }
}

void Indexer::run(int layer, const ttnn::Tensor& qr_fp8, const ttnn::Tensor& cos, const ttnn::Tensor& sin) {
    Buffers& b = env_.buffers;
    const Weights& w = env_.weights;
    const LayerInfo& info = env_.layers[layer];
    const int source = info.kv_source;
    const int ratio = info.compress_ratio;
    const auto R = static_cast<std::uint32_t>(env_.R);
    const std::uint32_t B = std::min<std::uint32_t>(R, kScoreBlockRows);
    const ttnn::Tensor& k = env_.shared.at(tile_name(source));
    const std::uint32_t T = k.logical_shape()[2];
    const ttnn::Tensor& col_iota = env_.shared.at("attn.indexer.col_iota." + std::to_string(T));

    // q: wq_b (FP8 class), 32 heads, RoPE, FP4; the scorer's bfp8_b copy (exact on FP4 values).
    linear(qr_fp8, w.at(layer, "attn.indexer.wq_b.weight"), lofi_, q_flat_);
    if (R != 32) {  // at R = 32 q_heads_ is a page view of q_flat_
        split_heads(q_flat_, static_cast<int>(kHeadsI), q_heads_);
    }
    rope(q_heads_, cos, sin, trans_, q_rope_);
    ops::round_fp4_e2m1(q_heads_, q_heads_, ops::Fp4Scale::E8M0_per32);
    if (env_.points != nullptr) {
        ttnn::Tensor flat = probe_copy(q_heads_);
        env_.point("indexer.q", layer, flat);
    }
    ttnn::typecast(q_heads_, ttnn::DataType::BFLOAT8_B, std::nullopt, q8_);
    // weights: REF's bf16 weights_proj, then the exact power-of-two scale.
    linear(b.attn_in, w.at(layer, "attn.indexer.weights_proj.weight"), hifi4_, weights_);
    ttnn::multiply(weights_, kWeightScale, std::nullopt, std::nullopt, weights_);

    const ttnn::Tensor visible = table_column(ratio == 2 ? env_.tables.visible2() : env_.tables.visible1());
    const ttnn::Tensor& valid_len = ratio == 2 ? env_.tables.valid_len2() : env_.tables.valid_len1();
    const bool computes = info.candidates == Candidates::computes;
    const bool applies = info.candidates == Candidates::applies;
    ttnn::Tensor pin;
    if (computes) {
        pin = table_column(env_.tables.candidate_pin());
    }
    ttnn::Tensor* candidates = nullptr;
    const CandidateConsts* cc = nullptr;
    if (computes || applies) {
        if (!candidates_.has_value() || candidates_->T != T) {
            throw std::logic_error("indexer: layer " + std::to_string(layer) + " has no candidate source of its T");
        }
        cc = &candidates_.value();
        candidates = &b.get("attn.candidates");
    }
    // The score probe: the masked scores of the step's visible columns (eager only).
    std::uint32_t probe_width = 0;
    std::vector<ttnn::Tensor> probe_parts;
    if (env_.points != nullptr) {
        const std::int64_t last = (env_.tables.start_pos() + env_.rows) / ratio;
        probe_width = std::clamp<std::uint32_t>(static_cast<std::uint32_t>((last + 31) / 32 * 32), 32, T);
    }
    ttnn::Tensor& out = picks(layer);
    for (std::uint32_t first = 0; first < R; first += B) {
        ttnn::Tensor scores;
        {
            const ttnn::Tensor raw =
                score_block(B == R ? q8_ : rows_of(q8_, first, B), k, B == R ? weights_ : rows_of(weights_, first, B));
            // The causal mask: -inf where the column is at or past the row's visible count (in fp32: column ids
            // above 256 are not exact in bf16).
            const ttnn::Tensor future =
                ttnn::ge(col_iota, B == R ? visible : rows_of(visible, first, B), ttnn::DataType::BFLOAT16);
            scores =
                ttnn::where(future, -std::numeric_limits<float>::infinity(), ttnn::to_layout(raw, ttnn::Layout::TILE));
        }
        if (computes) {
            const ttnn::Tensor blocks = candidate_blocks(*cc, scores, B == R ? pin : rows_of(pin, first, B));
            ttnn::experimental::slice_write(
                blocks, *candidates, {0, 0, first, 0}, {1, 1, first + B, kCandidateTopBlocks}, kStep);
        } else if (applies) {
            scores = mask_candidates(*cc, scores, B == R ? *candidates : rows_of(*candidates, first, B));
        }
        if (probe_width != 0) {
            probe_parts.push_back(ttnn::slice(
                scores,
                ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0},
                ttsl::SmallVector<std::uint32_t>{1, 1, B, probe_width},
                kStep));
        }
        const ttnn::Tensor top = top512(scores, valid_len);
        scores.deallocate();
        ttnn::experimental::slice_write(top, out, {0, 0, first, 0}, {1, 1, first + B, kIndexTopk}, kStep);
    }
    if (computes) {
        env_.point("indexer.candidates", layer, *candidates);
    }
    if (probe_width != 0) {
        ttnn::Tensor probe = probe_parts.size() == 1 ? probe_parts.front() : ttnn::concat(probe_parts, 2);
        probe_parts.clear();
        env_.point("indexer.score", layer, probe);
    }
}

}  // namespace ttiom::dense::attn
